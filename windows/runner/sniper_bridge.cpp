#include "sniper_bridge.h"

#include <flutter/standard_method_codec.h>
#include <psapi.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Globalization.h>
#include <winrt/Windows.Graphics.Imaging.h>
#include <winrt/Windows.Media.Ocr.h>
#include <winrt/Windows.Storage.Streams.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

namespace {

std::string WideToUtf8(const std::wstring& wstr) {
  if (wstr.empty()) return "";
  int size_needed = WideCharToMultiByte(
      CP_UTF8, 0, wstr.data(), static_cast<int>(wstr.size()), nullptr, 0, nullptr, nullptr);
  if (size_needed <= 0) return "";
  std::string str(size_needed, 0);
  WideCharToMultiByte(
      CP_UTF8, 0, wstr.data(), static_cast<int>(wstr.size()), str.data(), size_needed, nullptr, nullptr);
  return str;
}

std::string GetProcessFileName(HWND hwnd) {
  if (!hwnd || !IsWindow(hwnd)) return "";
  DWORD pid = 0;
  GetWindowThreadProcessId(hwnd, &pid);
  if (pid == 0) return "";
  HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (!proc) return "";
  wchar_t path_buf[MAX_PATH] = {0};
  DWORD len = MAX_PATH;
  std::string result;
  if (QueryFullProcessImageNameW(proc, 0, path_buf, &len)) {
    std::wstring full_path(path_buf, len);
    size_t pos = full_path.find_last_of(L"\\/");
    std::wstring name = (pos == std::wstring::npos) ? full_path : full_path.substr(pos + 1);
    result = WideToUtf8(name);
  }
  CloseHandle(proc);
  return result;
}

bool CaptureBottomHalfWindowBgra(HWND target, int& out_w, int& out_h, std::vector<uint8_t>& out_bgra) {
  RECT rc{};
  if (target && IsWindow(target) && GetWindowRect(target, &rc)) {
    int full_w = rc.right - rc.left;
    int full_h = rc.bottom - rc.top;
    if (full_w < 120 || full_h < 120) {
      rc.left = 0;
      rc.top = 0;
      rc.right = GetSystemMetrics(SM_CXSCREEN);
      rc.bottom = GetSystemMetrics(SM_CYSCREEN);
    }
  } else {
    rc.left = 0;
    rc.top = 0;
    rc.right = GetSystemMetrics(SM_CXSCREEN);
    rc.bottom = GetSystemMetrics(SM_CYSCREEN);
  }

  int width = rc.right - rc.left;
  int full_height = rc.bottom - rc.top;
  int top_y = rc.top + static_cast<int>(full_height * 0.45);
  int height = rc.bottom - top_y;
  if (width <= 0 || height <= 0) return false;

  HDC screen_dc = GetDC(nullptr);
  if (!screen_dc) return false;
  HDC mem_dc = CreateCompatibleDC(screen_dc);
  if (!mem_dc) {
    ReleaseDC(nullptr, screen_dc);
    return false;
  }

  BITMAPINFO bmi{};
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = width;
  bmi.bmiHeader.biHeight = -height;  // top-down
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 32;
  bmi.bmiHeader.biCompression = BI_RGB;

  void* bits = nullptr;
  HBITMAP dib = CreateDIBSection(screen_dc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
  if (!dib || !bits) {
    DeleteDC(mem_dc);
    ReleaseDC(nullptr, screen_dc);
    return false;
  }

  HGDIOBJ old_obj = SelectObject(mem_dc, dib);
  BitBlt(mem_dc, 0, 0, width, height, screen_dc, rc.left, top_y, SRCCOPY);

  out_w = width;
  out_h = height;
  size_t byte_count = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
  out_bgra.resize(byte_count);
  std::memcpy(out_bgra.data(), bits, byte_count);

  SelectObject(mem_dc, old_obj);
  DeleteObject(dib);
  DeleteDC(mem_dc);
  ReleaseDC(nullptr, screen_dc);
  return true;
}

std::string RunWinRtOcrOnBgra(int width, int height, const std::vector<uint8_t>& bgra) {
  try {
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
  } catch (...) {
    // Apartment already initialized on this thread; ignore.
  }

  try {
    using namespace winrt::Windows::Graphics::Imaging;
    using namespace winrt::Windows::Media::Ocr;
    using namespace winrt::Windows::Storage::Streams;
    using namespace winrt::Windows::Globalization;

    Language zh_tw(L"zh-Hant");
    OcrEngine engine(nullptr);
    if (OcrEngine::IsLanguageSupported(zh_tw)) {
      engine = OcrEngine::TryCreateFromLanguage(zh_tw);
    }
    if (!engine) {
      engine = OcrEngine::TryCreateFromUserProfileLanguages();
    }
    if (!engine) {
      Language en_us(L"en-US");
      engine = OcrEngine::TryCreateFromLanguage(en_us);
    }
    if (!engine) return "";

    DataWriter writer;
    writer.WriteBytes(bgra);
    IBuffer buffer = writer.DetachBuffer();

    SoftwareBitmap bitmap = SoftwareBitmap::CreateCopyFromBuffer(
        buffer, BitmapPixelFormat::Bgra8, width, height, BitmapAlphaMode::Ignore);

    OcrResult ocr_result = engine.RecognizeAsync(bitmap).get();
    std::vector<std::wstring> lines;
    for (const auto& line : ocr_result.Lines()) {
      std::wstring text(line.Text().c_str());
      if (text.size() >= 2) {
        lines.push_back(text);
      }
    }
    if (lines.empty()) return "";

    // Keep last 4 lines (most recent chat bubbles)
    size_t start_idx = lines.size() > 4 ? lines.size() - 4 : 0;
    std::wstringstream ss;
    for (size_t i = start_idx; i < lines.size(); ++i) {
      if (i > start_idx) ss << L"\n";
      ss << lines[i];
    }
    return WideToUtf8(ss.str());
  } catch (...) {
    return "";
  }
}

void SendCtrlV() {
  INPUT inputs[4] = {};
  inputs[0].type = INPUT_KEYBOARD;
  inputs[0].ki.wVk = VK_CONTROL;

  inputs[1].type = INPUT_KEYBOARD;
  inputs[1].ki.wVk = 'V';

  inputs[2].type = INPUT_KEYBOARD;
  inputs[2].ki.wVk = 'V';
  inputs[2].ki.dwFlags = KEYEVENTF_KEYUP;

  inputs[3].type = INPUT_KEYBOARD;
  inputs[3].ki.wVk = VK_CONTROL;
  inputs[3].ki.dwFlags = KEYEVENTF_KEYUP;

  SendInput(4, inputs, sizeof(INPUT));
}

}  // namespace

SniperBridge::~SniperBridge() { Unregister(); }

void SniperBridge::Initialize(HWND main_hwnd, flutter::BinaryMessenger* messenger) {
  main_hwnd_ = main_hwnd;
  if (main_hwnd_) {
    hotkey_registered_ = RegisterHotKey(main_hwnd_, kSniperHotkeyId, MOD_ALT, 'Q') != FALSE;
  }
  channel_ = std::make_unique<flutter::MethodChannel<flutter::EncodableValue>>(
      messenger, "com.memecilpbroad/native_sniper",
      &flutter::StandardMethodCodec::GetInstance());

  channel_->SetMethodCallHandler(
      [this](const flutter::MethodCall<flutter::EncodableValue>& call,
             std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result) {
        if (call.method_name() == "pasteToTarget") {
          bool minimize_self = true;
          if (const auto* args = std::get_if<flutter::EncodableMap>(call.arguments())) {
            auto it = args->find(flutter::EncodableValue("minimizeSelf"));
            if (it != args->end()) {
              if (const auto* b = std::get_if<bool>(&it->second)) {
                minimize_self = *b;
              }
            }
          }
          PasteToTargetWindow(minimize_self);
          result->Success(flutter::EncodableValue(true));
        } else if (call.method_name() == "minimizeSelf") {
          if (main_hwnd_) {
            ShowWindow(main_hwnd_, SW_MINIMIZE);
          }
          result->Success(flutter::EncodableValue(true));
        } else if (call.method_name() == "isHotkeyRegistered") {
          result->Success(flutter::EncodableValue(hotkey_registered_));
        } else if (call.method_name() == "triggerCapture") {
          HandleHotkey();
          result->Success(flutter::EncodableValue(true));
        } else {
          result->NotImplemented();
        }
      });
}

void SniperBridge::Unregister() {
  if (hotkey_registered_ && main_hwnd_) {
    UnregisterHotKey(main_hwnd_, kSniperHotkeyId);
    hotkey_registered_ = false;
  }
}

void SniperBridge::HandleHotkey() {
  if (!main_hwnd_) return;

  HWND fg = GetForegroundWindow();
  if (fg == main_hwnd_ && !IsIconic(main_hwnd_)) {
    ShowWindow(main_hwnd_, SW_MINIMIZE);
    return;
  }

  if (fg && fg != main_hwnd_) {
    target_hwnd_ = fg;
  }

  if (IsIconic(main_hwnd_)) {
    ShowWindow(main_hwnd_, SW_RESTORE);
  }
  SetWindowPos(main_hwnd_, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
  SetForegroundWindow(main_hwnd_);
  SetWindowPos(main_hwnd_, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);

  if (channel_) {
    channel_->InvokeMethod("onQuickSummon", nullptr);
  }
}

void SniperBridge::CaptureAndRunOcrAsync(HWND target_hwnd, std::string process_name) {
  int w = 0, h = 0;
  std::vector<uint8_t> bgra;
  if (!CaptureBottomHalfWindowBgra(target_hwnd, w, h, bgra)) {
    std::lock_guard<std::mutex> lock(result_mutex_);
    pending_ocr_text_ = "";
    pending_process_name_ = process_name;
    pending_target_hwnd_ = reinterpret_cast<int64_t>(target_hwnd);
    if (main_hwnd_) {
      PostMessage(main_hwnd_, kMsgSniperReady, 0, 0);
    }
    return;
  }

  std::thread([this, target_hwnd, process_name = std::move(process_name), w, h,
               bgra = std::move(bgra)]() {
    std::string ocr = RunWinRtOcrOnBgra(w, h, bgra);
    {
      std::lock_guard<std::mutex> lock(result_mutex_);
      pending_ocr_text_ = std::move(ocr);
      pending_process_name_ = process_name;
      pending_target_hwnd_ = reinterpret_cast<int64_t>(target_hwnd);
    }
    if (main_hwnd_) {
      PostMessage(main_hwnd_, kMsgSniperReady, 0, 0);
    }
  }).detach();
}

void SniperBridge::HandleSniperReadyMessage() {
  if (!channel_) return;

  std::string ocr;
  std::string proc;
  int64_t hwnd_val = 0;
  {
    std::lock_guard<std::mutex> lock(result_mutex_);
    ocr = pending_ocr_text_;
    proc = pending_process_name_;
    hwnd_val = pending_target_hwnd_;
  }

  if (main_hwnd_) {
    if (IsIconic(main_hwnd_)) {
      ShowWindow(main_hwnd_, SW_RESTORE);
    }
    SetWindowPos(main_hwnd_, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
    SetForegroundWindow(main_hwnd_);
    SetWindowPos(main_hwnd_, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
  }

  flutter::EncodableMap args;
  args[flutter::EncodableValue("ocrText")] = flutter::EncodableValue(ocr);
  args[flutter::EncodableValue("processName")] = flutter::EncodableValue(proc);
  args[flutter::EncodableValue("targetHwnd")] = flutter::EncodableValue(hwnd_val);
  channel_->InvokeMethod("onSniperTriggered", std::make_unique<flutter::EncodableValue>(args));
}

void SniperBridge::PasteToTargetWindow(bool minimize_self) {
  if (minimize_self && main_hwnd_) {
    ShowWindow(main_hwnd_, SW_MINIMIZE);
  }
  if (target_hwnd_ && IsWindow(target_hwnd_)) {
    if (IsIconic(target_hwnd_)) {
      ShowWindow(target_hwnd_, SW_RESTORE);
    }
    SetForegroundWindow(target_hwnd_);
    Sleep(180);
    SendCtrlV();
  }
}
