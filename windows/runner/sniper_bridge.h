#ifndef RUNNER_SNIPER_BRIDGE_H_
#define RUNNER_SNIPER_BRIDGE_H_

#include <flutter/binary_messenger.h>
#include <flutter/encodable_value.h>
#include <flutter/method_channel.h>
#include <windows.h>

#include <memory>
#include <mutex>
#include <string>

class SniperBridge {
 public:
  static constexpr int kSniperHotkeyId = 0x4D52;  // 'MR'
  static constexpr UINT kMsgSniperReady = WM_APP + 101;

  SniperBridge() = default;
  ~SniperBridge();

  void Initialize(HWND main_hwnd, flutter::BinaryMessenger* messenger);
  void Unregister();

  void HandleHotkey();
  void HandleSniperReadyMessage();

 private:
  void CaptureAndRunOcrAsync(HWND target_hwnd, std::string process_name);
  void PasteToTargetWindow(bool minimize_self);

  HWND main_hwnd_ = nullptr;
  HWND target_hwnd_ = nullptr;
  bool hotkey_registered_ = false;
  std::unique_ptr<flutter::MethodChannel<flutter::EncodableValue>> channel_;

  std::mutex result_mutex_;
  std::string pending_ocr_text_;
  std::string pending_process_name_;
  int64_t pending_target_hwnd_ = 0;
};

#endif  // RUNNER_SNIPER_BRIDGE_H_
