import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' show AppExitResponse;
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';
import 'package:super_clipboard/super_clipboard.dart';
import 'package:super_drag_and_drop/super_drag_and_drop.dart' hide Formats;
import 'package:audioplayers/audioplayers.dart';

void main() => runApp(const MemeClipboardApp());

class MemeClipboardApp extends StatelessWidget {
  const MemeClipboardApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: '全格式動圖中繼剪貼簿',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.deepOrange,
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const HomeScreen(),
    );
  }
}

class MediaItem {
  final String id;
  final String title;
  final String url;
  final String? fullUrl;
  final String? thumbnailUrl;
  final String sourceName;
  final List<String> tags;
  final bool isLocalFile;
  final bool isAudio;
  final bool isAnimated;

  MediaItem({
    required this.id,
    required this.title,
    required this.url,
    this.fullUrl,
    this.thumbnailUrl,
    required this.sourceName,
    this.tags = const [],
    this.isLocalFile = false,
    this.isAudio = false,
    this.isAnimated = false,
  });

  Map<String, dynamic> toJson() => {
        'id': id,
        'title': title,
        'url': url,
        if (fullUrl != null) 'fullUrl': fullUrl,
        if (thumbnailUrl != null) 'thumbnailUrl': thumbnailUrl,
        'sourceName': sourceName,
        'tags': tags,
        'isLocalFile': isLocalFile,
        'isAudio': isAudio,
        'isAnimated': isAnimated,
      };

  factory MediaItem.fromJson(Map<String, dynamic> json) => MediaItem(
        id: json['id'] ?? '',
        title: json['title'] ?? '自訂項目',
        url: json['url'] ?? '',
        fullUrl: json['fullUrl'],
        thumbnailUrl: json['thumbnailUrl'],
        sourceName: json['sourceName'] ?? '雲端小簿子',
        tags: List<String>.from(json['tags'] ?? []),
        isLocalFile: json['isLocalFile'] ?? false,
        isAudio: json['isAudio'] ?? false,
        isAnimated: json['isAnimated'] ?? false,
      );
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen>
    with SingleTickerProviderStateMixin, WidgetsBindingObserver {
  late TabController _tabController;
  late final AppLifecycleListener _lifecycleListener;
  final TextEditingController _searchController = TextEditingController();
  final FocusNode _searchFocusNode = FocusNode();
  final ScrollController _memeScrollController = ScrollController();
  final ScrollController _gifScrollController = ScrollController();
  final ScrollController _audioScrollController = ScrollController();
  final AudioPlayer _audioPlayer = AudioPlayer();

  // =========================================================================
  // Supabase Storage 雲端圖床設定（僅用於永久小簿子收藏）
  // =========================================================================
  static const String _supabaseUrl = 'https://wmwqznohaptyuiqkeadw.supabase.co';
  static const String _supabaseAnonKey =
      'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Indtd3F6bm9oYXB0eXVpcWtlYWR3Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY0NDY1ODcsImV4cCI6MjExMjAyMjU4N30.B1wxzkupwBKuPQNBw-eqUWmF8LC_PHLYTczv8DCkCvA';
  static const String _supabaseBucket = 'memes';

  // =========================================================================
  // Gemini 視覺模型與 Python MemeRAG 混合檢索設定
  // =========================================================================
  // 請在系統設定介面手動輸入你的 Gemini API Key（不將預設 Key 編譯進正式版執行檔）
  static const String _geminiApiKey = '';
  // ignore: unused_field
  static const MethodChannel _sniperChannel =
      MethodChannel('com.memecilpbroad/native_sniper');
  // ignore: unused_field
  bool _sniperDialogOpen = false;
  static const String _defaultRagBaseUrl = String.fromEnvironment(
    'RAG_BASE_URL',
    defaultValue: 'http://127.0.0.1:8000',
  );
  String _ragBaseUrl = _defaultRagBaseUrl;
  final List<MediaItem> _sessionTeachMissItems = [];
  String _customGeminiApiKey = '';
  String _giphyApiKey = '';
  List<MediaItem> _aiSearchResults = [];
  String _aiExpandedHint = '';
  bool _isAiSearching = false;
  bool _enableWebAiSearch = true;
  bool _preferPrivateLibrary = true;
  bool _notebookShowAudioOnly = false;
  String _webAiStatusHint = '';
  final Map<String, String> _webAiMatchReasons = {};
  final Map<String, String> _webThumbnailUrls = {};
  final Map<String, String> _aiNotebookMatchReasons = {};
  final Map<String, String> _aiNotebookSimilarities = {};
  final Set<String> _autoIngestedUrls = {};
  bool _isRagConnected = false;
  bool _isRagWarmingUp = false;
  int _healthConsecutiveFailures = 0;
  final Map<String, String> _mediaDistillStates = {};
  final Map<String, String> _mediaDistillSummaries = {};
  bool _isTeachingMiss = false;
  bool _autoMinimizeAfterCopy = true;
  bool _isRagFinetuned = false;
  int _ragMemeCount = 0;
  Timer? _ragHealthTimer;
  Process? _backendProcess;

  int _currentTabIndex = 0; // 0: 全部, 1: 真動圖 (GIF), 2: 迷因語音, 3: 雲端小簿子
  String _searchQuery = '';
  bool _isProcessing = false;
  String? _playingAudioId;

  // --- 本機帳號與密碼驗證狀態 ---
  String? _currentUserAccount;
  Map<String, String> _registeredAccounts = {};
  List<MediaItem> _myNotebookItems = [];

  // --- 1. 全部網路梗圖 ---
  final List<MediaItem> _memes = [];
  final Set<String> _loadedMemeIds = {};
  final Set<String> _brokenUrls = {};
  int _memeOffset = 0;
  bool _isMemeLoading = false;
  bool _isMemeLoadingMore = false;

  // --- 2. 真動圖 (GIF)（單頁上限 16 張，防止 Windows D3D11 TDR 崩潰） ---
  static const int _maxGifDisplayCount = 16;
  final List<MediaItem> _gifs = [];
  final Set<String> _loadedGifIds = {};
  int _gifOffset = 0;
  bool _isGifLoading = false;
  bool _isGifLoadingMore = false;

  // --- 3. 迷因語音庫 ---
  String _selectedAudioCategory = '全部';
  final List<String> _audioCategories = const [
    '全部',
    '經典BGM',
    '綜藝音效',
    '戲劇震驚',
    '動漫遊戲',
  ];
  final List<MediaItem> _audios = [];
  final Set<String> _loadedAudioIds = {};
  int _audioPage = 1;
  bool _isAudioLoading = true;
  bool _isAudioLoadingMore = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_clearTempRelayFolder(silent: true));
    _clearTeachMissTempFolderSync();

    _lifecycleListener = AppLifecycleListener(
      onExitRequested: () async {
        _clearTempRelayFolderSync();
        _clearTeachMissTempFolderSync();
        _cleanupLocalBackendSync();
        return AppExitResponse.exit;
      },
    );

    if (Platform.isWindows) {
      _sniperChannel.setMethodCallHandler((call) async {
        if (call.method == 'onQuickSummon' && mounted) {
          _searchFocusNode.requestFocus();
          _searchController.selection = TextSelection(
            baseOffset: 0,
            extentOffset: _searchController.text.length,
          );
        }
      });
    }

    unawaited(_initBackendStartup());

    _tabController = TabController(length: 4, vsync: this);
    _tabController.addListener(() {
      if (_tabController.indexIsChanging) return;
      setState(() => _currentTabIndex = _tabController.index);
    });

    _loadLocalAccounts();
    _ragHealthTimer = Timer.periodic(
      const Duration(seconds: 12),
      (_) => unawaited(_checkMemeRagHealth()),
    );
    _fetchAudios(isRefresh: true);

    _memeScrollController.addListener(() {
      if (_searchQuery.trim().isEmpty) return;
      if (_memeScrollController.position.pixels >=
              _memeScrollController.position.maxScrollExtent - 300 &&
          !_isMemeLoading &&
          !_isMemeLoadingMore &&
          _memes.length < 96) {
        _fetchMemesByKeyword(isRefresh: false);
      }
    });

    _gifScrollController.addListener(() {
      if (_searchQuery.trim().isEmpty) return;
      if (_gifScrollController.position.pixels >=
              _gifScrollController.position.maxScrollExtent - 300 &&
          !_isGifLoading &&
          !_isGifLoadingMore &&
          _gifs.length < 60) {
        _fetchAnimationsByKeyword(isRefresh: false);
      }
    });

    _audioScrollController.addListener(() {
      if (_audioScrollController.position.pixels >=
              _audioScrollController.position.maxScrollExtent - 200 &&
          !_isAudioLoading &&
          !_isAudioLoadingMore) {
        _fetchAudios(isRefresh: false);
      }
    });
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.detached) {
      _clearTempRelayFolderSync();
      _clearTeachMissTempFolderSync();
      _cleanupLocalBackendSync();
    }
  }

  Future<void> _initBackendStartup() async {
    await _loadSavedApiKeys();
    final isLocalTarget = _ragBaseUrl.contains('127.0.0.1') ||
        _ragBaseUrl.contains('localhost');
    if (isLocalTarget) {
      await _ensureLocalBackendRunning();
    } else {
      await _checkMemeRagHealth();
    }
  }

  Future<void> _ensureLocalBackendRunning() async {
    if (!Platform.isWindows) return;
    final lowerBase = _ragBaseUrl.toLowerCase();
    if (!lowerBase.contains('127.0.0.1') && !lowerBase.contains('localhost')) {
      return;
    }
    try {
      final exeDir = File(Platform.resolvedExecutable).parent.path;
      final backendDir = '$exeDir${Platform.pathSeparator}meme_backend';
      final exePath = '$backendDir${Platform.pathSeparator}meme_backend.exe';
      if (!await File(exePath).exists()) return;

      try {
        final resp = await http
            .get(Uri.parse('http://127.0.0.1:8000/docs'))
            .timeout(const Duration(milliseconds: 500));
        if (resp.statusCode >= 200 && resp.statusCode < 500) {
          await _checkMemeRagHealth();
          return;
        }
      } catch (_) {
        // 後端尚未運行，繼續背景啟動
      }

      if (mounted) {
        setState(() => _isRagWarmingUp = true);
      }

      _backendProcess = await Process.start(
        exePath,
        [],
        workingDirectory: backendDir,
        mode: ProcessStartMode.detachedWithStdio,
      );
      unawaited(_backendProcess!.stdout.drain<void>().catchError((_) {}));
      unawaited(_backendProcess!.stderr.drain<void>().catchError((_) {}));
      debugPrint(
          '[BackendLifecycle] 已背景啟動 meme_backend.exe (PID: ${_backendProcess?.pid})');

      // 暖機輪詢重試（Warm-up Polling）：PyTorch 與 memerag-bge-zh 載入約需 5~15 秒
      // 每隔 1.5 秒輪詢一次健康檢查 API，最多重試 15 次（約 22.5 秒）
      for (int attempt = 0; attempt < 15; attempt++) {
        await Future.delayed(const Duration(milliseconds: 1500));
        if (!mounted) return;
        await _checkMemeRagHealth();
        if (_isRagConnected) {
          if (mounted) setState(() => _isRagWarmingUp = false);
          return;
        }
      }
      if (mounted) {
        setState(() => _isRagWarmingUp = false);
      }
    } catch (e) {
      if (mounted) {
        setState(() => _isRagWarmingUp = false);
      }
      debugPrint('[BackendLifecycle] 啟動 meme_backend.exe 失敗：$e');
    }
  }

  void _cleanupLocalBackendSync() {
    final proc = _backendProcess;
    if (proc == null) return;
    _backendProcess = null;
    try {
      Process.runSync('taskkill', ['/F', '/T', '/PID', '${proc.pid}']);
    } catch (_) {}
  }

  @override
  void dispose() {
    _ragHealthTimer?.cancel();
    _lifecycleListener.dispose();
    WidgetsBinding.instance.removeObserver(this);
    _clearTempRelayFolderSync();
    _clearTeachMissTempFolderSync();
    _cleanupLocalBackendSync();
    _tabController.dispose();
    _searchController.dispose();
    _searchFocusNode.dispose();
    _memeScrollController.dispose();
    _gifScrollController.dispose();
    _audioScrollController.dispose();
    _audioPlayer.dispose();
    super.dispose();
  }

  // =========================================================================
  // Gemini 前端直連視覺辨識（自動辨識畫面角色、動作、情緒與情境）
  // =========================================================================
  /// 呼叫 Gemini 視覺模型解析圖片裡的人物、文字、動作與情緒（含多模型容錯）
String _lastGeminiError = '';

  /// 呼叫 Gemini 視覺模型解析圖片裡的人物、文字、動作與情緒
  Future<String> _analyzeImageWithGeminiVision(
      Uint8List bytes, String mimeType) async {
    final key = _customGeminiApiKey.trim().isNotEmpty
        ? _customGeminiApiKey.trim()
        : _geminiApiKey.trim();
    if (key.isEmpty || key.contains('你的')) {
      _lastGeminiError = '尚未填入 API Key';
      return '';
    }
    _lastGeminiError = '';

    final models = [
      'gemini-2.5-flash',
      'gemini-3.6-flash',
      'gemini-3.5-flash-lite',
    ];
    for (final model in models) {
      try {
        final uri = Uri.parse(
            'https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent');
        final resp = await http
            .post(
              uri,
              headers: {
                'Content-Type': 'application/json',
                'x-goog-api-key': key,
              },
              body: jsonEncode({
                'contents': [
                  {
                    'parts': [
                      {
                        'text': '請用繁體中文精簡描述這張梗圖的內容，供日後搜尋：'
                            '1. 畫面裡的角色或動物是誰（例如：派大星、海綿寶寶、奶龍、黑貓、動漫角色名稱等）'
                            '2. 圖片上的所有中文字幕（OCR完整辨識）'
                            '3. 表情、動作與適合的聊天情境。'
                            '請直接輸出關鍵詞與短句，用空白分隔，不要分行。'
                      },
                      {
                        'inline_data': {
                          'mime_type': mimeType,
                          'data': base64Encode(bytes),
                        }
                      }
                    ]
                  }
                ]
              }),
            )
            .timeout(const Duration(seconds: 20));

        if (resp.statusCode == 200) {
          final data = jsonDecode(utf8.decode(resp.bodyBytes));
          final text = data['candidates']?[0]?['content']?['parts']?[0]?['text']
                  ?.toString()
                  .replaceAll('\n', ' ')
                  .trim() ??
              '';
          if (text.isNotEmpty) return text;
        } else {
          final errJson = jsonDecode(utf8.decode(resp.bodyBytes));
          _lastGeminiError =
              'HTTP ${resp.statusCode}: ${errJson['error']?['message'] ?? resp.body}';
        }
      } catch (e) {
        _lastGeminiError = '連線異常: $e';
      }
    }
    return '';
  }

  /// 在背景為指定小簿子項目補上 Gemini 視覺描述（辨識人物與情境）
  void _enrichNotebookItemWithGeminiVision(
      String itemId, Uint8List bytes, String mimeType) {
    unawaited(() async {
      final aiDesc = await _analyzeImageWithGeminiVision(bytes, mimeType);
      if (aiDesc.isEmpty || !mounted) return;
      final idx = _myNotebookItems.indexWhere((e) => e.id == itemId);
      if (idx == -1) return;
      final old = _myNotebookItems[idx];
      final cleanedTags =
          old.tags.where((t) => !t.startsWith('AI:')).toList();
      cleanedTags.add('AI:$aiDesc');
      setState(() {
        _myNotebookItems[idx] = MediaItem(
          id: old.id,
          title: old.title,
          url: old.url,
          sourceName: old.sourceName,
          tags: cleanedTags,
          isLocalFile: old.isLocalFile,
          isAudio: old.isAudio,
          isAnimated: old.isAnimated,
        );
      });
      await _saveCurrentAccountNotebook();
    }());
  }

/// 批次為小簿子舊圖進行 AI 辨識，並與後端 ChromaDB 雙向同步（上傳補建索引 + 匯入後端既有梗圖）
  Future<void> _batchAnalyzeAllNotebookItems() async {
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('🔄 正在與 MemeRAG ChromaDB 進行雙向同步與 AI 補掃...')),
    );

    int uploadedOrAnalyzedCount = 0;
    int importedFromChromaCount = 0;
    int backfilledFromChromaCount = 0;
    String lastRecognizedPreview = '';

    // 1) 後端 ChromaDB -> 前端小簿子：取得目前向量庫所有梗圖，補齊標籤或匯入缺漏項目
    final Set<String> indexedPaths = {};
    final Set<String> indexedUrls = {};
    final Map<String, String> chromaDescByKey = {};

    try {
      final listResp = await http
          .get(Uri.parse('$_ragBaseUrl/api/memes/list'))
          .timeout(const Duration(seconds: 5));
      if (listResp.statusCode == 200) {
        final listData = jsonDecode(utf8.decode(listResp.bodyBytes));
        final List<dynamic> chromaItems = listData['items'] ?? [];
        for (final raw in chromaItems) {
          final String cid = (raw['id'] ?? '').toString();
          final String cPath = (raw['file_path'] ?? '').toString();
          final String cPubUrl = (raw['public_url'] ?? '').toString();
          final Map<String, dynamic> meta =
              Map<String, dynamic>.from(raw['metadata'] ?? {});

          if (cPath.isNotEmpty) indexedPaths.add(cPath.toLowerCase());
          if (cPubUrl.isNotEmpty) indexedUrls.add(cPubUrl.toLowerCase());

          final aliases = (meta['community_aliases'] ?? '').toString();
          final ocr = (meta['ocr_and_lyrics'] ?? '').toString();
          final visual = (meta['visual_description'] ?? '').toString();
          final emotions = (meta['emotion_tags'] ?? '').toString();
          final aiSummary = [aliases, ocr, visual, emotions]
              .where((s) => s.trim().isNotEmpty && s.trim() != '無')
              .join(' ')
              .trim();

          if (cPath.isNotEmpty && aiSummary.isNotEmpty) {
            chromaDescByKey[cPath.toLowerCase()] = aiSummary;
          }
          if (cPubUrl.isNotEmpty && aiSummary.isNotEmpty) {
            chromaDescByKey[cPubUrl.toLowerCase()] = aiSummary;
          }

          final bool existsInNotebook = _myNotebookItems.any((item) {
            final u = item.url.toLowerCase();
            return item.id == cid ||
                (cPath.isNotEmpty && u == cPath.toLowerCase()) ||
                (cPubUrl.isNotEmpty && u == cPubUrl.toLowerCase());
          });

          if (!existsInNotebook && cPath.isNotEmpty) {
            final bool isRemote = cPath.startsWith('http');
            final bool localExists = !isRemote && await File(cPath).exists();
            if (isRemote || localExists) {
              final List<String> parsedEmotions = emotions
                  .split(RegExp(r'[,，]'))
                  .map((e) => e.trim())
                  .where((e) => e.isNotEmpty)
                  .take(4)
                  .toList();
              final String firstAlias = aliases
                  .split(RegExp(r'[,，]'))
                  .map((e) => e.trim())
                  .firstWhere((e) => e.isNotEmpty, orElse: () => '');
              final String derivedTitle = (ocr.isNotEmpty && ocr != '無')
                  ? ocr
                  : (firstAlias.isNotEmpty
                      ? firstAlias
                      : cPath.split(RegExp(r'[\\/]')).last);

              if (mounted) {
                setState(() {
                  _myNotebookItems.add(
                    MediaItem(
                      id: cid.isNotEmpty ? cid : cPath,
                      title: derivedTitle,
                      url: cPath,
                      sourceName: 'MemeRAG ChromaDB 同步',
                      tags: [
                        ...parsedEmotions,
                        if (aiSummary.isNotEmpty) 'AI:$aiSummary',
                      ],
                      isLocalFile: !isRemote,
                      isAnimated: _detectAnimatedByUrl(cPath),
                    ),
                  );
                });
                importedFromChromaCount++;
              }
            }
          }
        }
      }
    } catch (_) {}

    // 用 ChromaDB 現有描述回填小簿子裡缺少 AI:... 標籤的項目
    for (int i = 0; i < _myNotebookItems.length; i++) {
      final item = _myNotebookItems[i];
      if (!item.tags.any((t) => t.startsWith('AI:'))) {
        final desc = chromaDescByKey[item.url.toLowerCase()];
        if (desc != null && desc.isNotEmpty && mounted) {
          setState(() {
            _myNotebookItems[i] = MediaItem(
              id: item.id,
              title: item.title,
              url: item.url,
              sourceName: item.sourceName,
              tags: [...item.tags, 'AI:$desc'],
              isLocalFile: item.isLocalFile,
              isAudio: item.isAudio,
              isAnimated: item.isAnimated,
            );
          });
          backfilledFromChromaCount++;
        }
      }
    }

    // 2) 前端小簿子 -> 後端 ChromaDB：找出尚未 AI 辨識或尚未進 ChromaDB 的舊圖
    final targets = _myNotebookItems.where((item) {
      if (item.isAudio || item.url.toLowerCase().contains('.mp4')) return false;
      final lowerUrl = item.url.toLowerCase();
      final missingAiTag = !item.tags.any((t) => t.startsWith('AI:'));
      final missingInChroma = !indexedPaths.contains(lowerUrl) &&
          !indexedUrls.contains(lowerUrl);
      return missingAiTag || missingInChroma;
    }).toList();

    for (final item in targets) {
      try {
        Uint8List? bytes;
        if (item.isLocalFile && await File(item.url).exists()) {
          bytes = await File(item.url).readAsBytes();
        } else if (item.url.startsWith('http')) {
          final uri = Uri.parse(item.url);
          final resp = await http.get(uri, headers: {
            'User-Agent':
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': '${uri.scheme}://${uri.host}/',
          }).timeout(const Duration(seconds: 12));
          if (resp.statusCode == 200) {
            bytes = resp.bodyBytes;
          } else {
            _lastGeminiError = '圖片下載失敗 (HTTP ${resp.statusCode})';
          }
        }

        if (bytes != null && bytes.isNotEmpty) {
          final visibleTags =
              item.tags.where((t) => !t.startsWith('AI:')).join(' ');
          final hint = '${item.title} $visibleTags'.trim();
          final filename = item.url.split(RegExp(r'[\\/]')).last.split('?').first;
          final safeFilename =
              filename.isEmpty ? '${item.id}.png' : filename;

          String aiDesc = '';
          // 優先透過後端 /api/memes/upload 一次完成 Gemini 解析與 ChromaDB 向量入庫
          try {
            final req = http.MultipartRequest(
              'POST',
              Uri.parse('$_ragBaseUrl/api/memes/upload'),
            );
            req.fields['user_hint'] = hint;
            req.fields['source_type'] = 'notebook';
            if (item.url.startsWith('http')) {
              req.fields['public_url'] = item.url;
            }
            req.files.add(http.MultipartFile.fromBytes(
              'file',
              bytes,
              filename: safeFilename,
            ));
            final streamed =
                await req.send().timeout(const Duration(seconds: 35));
            if (streamed.statusCode == 200) {
              final bodyStr = await streamed.stream.bytesToString();
              final bodyJson = jsonDecode(bodyStr);
              final meta = bodyJson['data']?['metadata'] ?? {};
              final aliases = (meta['community_aliases'] is List)
                  ? (meta['community_aliases'] as List).join(', ')
                  : '';
              final ocr = (meta['ocr_and_lyrics'] ?? '').toString();
              final visual = (meta['visual_description'] ?? '').toString();
              aiDesc = [aliases, ocr, visual]
                  .where((s) => s.trim().isNotEmpty && s.trim() != '無')
                  .join(' ')
                  .trim();
            }
          } catch (_) {}

          // 若後端離線，退回前端直連 Gemini 視覺辨識
          if (aiDesc.isEmpty && !item.tags.any((t) => t.startsWith('AI:'))) {
            final mime = item.url.toLowerCase().contains('.gif')
                ? 'image/gif'
                : (item.url.toLowerCase().contains('.jpg') ||
                        item.url.toLowerCase().contains('.jpeg')
                    ? 'image/jpeg'
                    : 'image/png');
            aiDesc = await _analyzeImageWithGeminiVision(bytes, mime);
          }

          if (aiDesc.isNotEmpty && mounted) {
            final idx = _myNotebookItems.indexWhere((e) => e.id == item.id);
            if (idx != -1) {
              final old = _myNotebookItems[idx];
              final newTags = [
                ...old.tags.where((t) => !t.startsWith('AI:')),
                'AI:$aiDesc',
              ];
              setState(() {
                _myNotebookItems[idx] = MediaItem(
                  id: old.id,
                  title: old.title,
                  url: old.url,
                  sourceName: old.sourceName,
                  tags: newTags,
                  isLocalFile: old.isLocalFile,
                  isAudio: old.isAudio,
                  isAnimated: old.isAnimated,
                );
              });
              uploadedOrAnalyzedCount++;
              lastRecognizedPreview = aiDesc;
            }
          }
        }
      } catch (e) {
        _lastGeminiError = '$e';
      }
    }

    await _saveCurrentAccountNotebook();
    unawaited(_checkMemeRagHealth());
    if (!mounted) return;

    final int totalChanges = uploadedOrAnalyzedCount +
        importedFromChromaCount +
        backfilledFromChromaCount;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        duration: const Duration(seconds: 5),
        content: Text(
          totalChanges > 0
              ? '🎉 雙向同步完成！入庫/補掃 $uploadedOrAnalyzedCount 張、匯入 ChromaDB $importedFromChromaCount 張、回填 $backfilledFromChromaCount 張${lastRecognizedPreview.isNotEmpty ? "（$lastRecognizedPreview）" : ""}'
              : (targets.isEmpty
                  ? '✅ 小簿子與 ChromaDB 向量庫已完全同步！'
                  : '⚠️ 同步失敗（$_lastGeminiError）'),
        ),
      ),
    );
  }
  // =========================================================================
  // 中繼暫存資料夾與 Supabase 雲端儲存管理
  // =========================================================================
  Future<Directory> _getRelayTempDir() async {
    final tempRoot = await getTemporaryDirectory();
    final relayDir = Directory('${tempRoot.path}/meme_clipboard_relay');
    if (!await relayDir.exists()) {
      await relayDir.create(recursive: true);
    }
    return relayDir;
  }

  Future<void> _clearTempRelayFolder({bool silent = false}) async {
    try {
      final relayDir = await _getRelayTempDir();
      if (await relayDir.exists()) {
        await relayDir.delete(recursive: true);
      }
      if (!silent && mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('🧹 已徹底清空本機中繼暫存資料夾！'),
            duration: Duration(seconds: 2),
          ),
        );
      }
    } catch (_) {}
  }

  void _clearTempRelayFolderSync() {
    try {
      final tempRoot = Directory.systemTemp;
      final relayDir = Directory('${tempRoot.path}/meme_clipboard_relay');
      if (relayDir.existsSync()) {
        relayDir.deleteSync(recursive: true);
      }
    } catch (_) {}
  }

  Future<Directory> _getTeachMissTempDir() async {
    final tempRoot = await getTemporaryDirectory();
    final dir = Directory('${tempRoot.path}/meme_teach_miss_session');
    if (!await dir.exists()) {
      await dir.create(recursive: true);
    }
    return dir;
  }

  void _clearTeachMissTempFolderSync() {
    try {
      final tempRoot = Directory.systemTemp;
      final dir = Directory('${tempRoot.path}/meme_teach_miss_session');
      if (dir.existsSync()) {
        dir.deleteSync(recursive: true);
      }
    } catch (_) {}
  }

  void _prependSessionTeachMissMatches({
    required String query,
    required List<MediaItem> targetList,
    required Set<String> loadedIds,
    required bool gifOnly,
  }) {
    final qLower = query.trim().toLowerCase();
    if (qLower.isEmpty || _sessionTeachMissItems.isEmpty) return;
    final qCompact = qLower.replaceAll(RegExp(r'\s+'), '');

    for (final item in _sessionTeachMissItems.reversed) {
      if (gifOnly && !item.isAnimated) continue;
      final titleCompact =
          item.title.toLowerCase().replaceAll(RegExp(r'\s+'), '');
      final tagMatch = item.tags.any((t) {
        final tl = t.toLowerCase().replaceAll(RegExp(r'\s+'), '');
        return tl == qCompact || tl.contains(qCompact) || qCompact.contains(tl);
      });
      if (titleCompact.contains(qCompact) ||
          qCompact.contains(titleCompact) ||
          tagMatch) {
        if (!loadedIds.contains(item.url)) {
          loadedIds.add(item.url);
          targetList.insert(0, item);
        }
      }
    }
  }

  String _unwrapMetaAndCleanUrl(String rawUrl) {
    final trimmed = rawUrl.trim();
    if (trimmed.startsWith('blob:')) {
      throw Exception('偵測到瀏覽器暫存 blob 網址，請改點「複製圖片」或直接複製該則動圖連結');
    }

    final uri = Uri.tryParse(trimmed);
    if (uri != null &&
        (uri.host.contains('fbcdn.net') || uri.host.contains('instagram.com'))) {
      final innerUrl = uri.queryParameters['url'];
      if (innerUrl != null && innerUrl.startsWith('http')) {
        return innerUrl;
      }
    }
    return trimmed;
  }

  /// 解析 Klipy / Tenor / GIPHY 等網頁連結，強制優先抽出 .gif / .webp（最後才退回 .mp4）
  Future<String> _resolveWebPageToDirectMediaUrl(String url) async {
    final parsedUri = Uri.tryParse(url);
    final lowerPath = (parsedUri?.path ?? url).toLowerCase();
    if (lowerPath.endsWith('.gif') ||
        lowerPath.endsWith('.webp') ||
        lowerPath.endsWith('.mp4') ||
        lowerPath.endsWith('.png') ||
        lowerPath.endsWith('.jpg') ||
        lowerPath.endsWith('.jpeg')) {
      return url;
    }

    // Tenor 網頁連結（常見於 Discord 複製的 GIF 連結）：直接嘗試 .gif 重導向與 oEmbed API
    if (parsedUri != null &&
        parsedUri.host.toLowerCase().contains('tenor.com') &&
        parsedUri.path.toLowerCase().contains('/view/')) {
      try {
        final noQuery = url.split('?').first.replaceAll(RegExp(r'/+$'), '');
        final gifCandidate = noQuery.endsWith('.gif') ? noQuery : '$noQuery.gif';
        final headResp = await http
            .head(Uri.parse(gifCandidate), headers: {
              'User-Agent':
                  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            })
            .timeout(const Duration(seconds: 6));
        final ct = (headResp.headers['content-type'] ?? '').toLowerCase();
        if (headResp.statusCode == 200 && ct.contains('image/')) {
          return gifCandidate;
        }
      } catch (_) {}
      try {
        final oembedUri = Uri.https('tenor.com', '/oembed', {'url': url});
        final oeResp =
            await http.get(oembedUri).timeout(const Duration(seconds: 6));
        if (oeResp.statusCode == 200) {
          final oeJson = jsonDecode(utf8.decode(oeResp.bodyBytes));
          final directUrl = (oeJson['url'] ?? '').toString().trim();
          if (directUrl.startsWith('http')) {
            return directUrl;
          }
        }
      } catch (_) {}
    }

    try {
      final resp = await http.get(Uri.parse(url), headers: {
        'User-Agent':
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept':
            'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
        'Accept-Language': 'zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7',
        'Referer': 'https://klipy.com/',
      }).timeout(const Duration(seconds: 10));

      final contentType = resp.headers['content-type'] ?? '';
      if (contentType.startsWith('image/') ||
          contentType.startsWith('video/') ||
          contentType.startsWith('audio/')) {
        return url;
      }

      if (resp.statusCode == 200) {
        final html = utf8.decode(resp.bodyBytes, allowMalformed: true);
        final unescapedHtml = html
            .replaceAll(r'\/', '/')
            .replaceAll(r'\u002F', '/')
            .replaceAll('&amp;', '&');

        final allMatches = RegExp(
          r'https?://[^"\s<>\\]+\.(?:gif|webp|mp4)(?:\?[^"\s<>\\]*)?',
          caseSensitive: false,
        )
            .allMatches(unescapedHtml)
            .map((m) => m.group(0)!)
            .where((u) =>
                !u.toLowerCase().contains('logo') &&
                !u.toLowerCase().contains('favicon') &&
                !u.toLowerCase().contains('avatar'))
            .toList();

        // 優先找專屬 CDN 的 .gif -> 任意 .gif -> 專屬 CDN 的 .webp -> 任意 .webp
        for (final ext in ['.gif', '.webp']) {
          for (final u in allMatches) {
            final lu = u.toLowerCase();
            if (lu.contains(ext) &&
                (lu.contains('klipy.com') ||
                    lu.contains('tenor.com') ||
                    lu.contains('giphy.com'))) {
              return u;
            }
          }
          for (final u in allMatches) {
            if (u.toLowerCase().contains(ext)) return u;
          }
        }

        // 讀取 og:image / twitter:image（確認不是 .mp4）
        final ogImgMatch = RegExp(
          r'<meta[^>]+(?:property|name)=["\x27](?:og:image|twitter:image)["\x27][^>]+content=["\x27](https?://[^"\x27]+)["\x27]|<meta[^>]+content=["\x27](https?://[^"\x27]+)["\x27][^>]+(?:property|name)=["\x27](?:og:image|twitter:image)["\x27]',
          caseSensitive: false,
        ).firstMatch(unescapedHtml);
        final ogImg = ogImgMatch?.group(1) ?? ogImgMatch?.group(2);
        if (ogImg != null && !ogImg.toLowerCase().contains('.mp4')) {
          return ogImg;
        }

        if (allMatches.isNotEmpty) {
          return allMatches.first;
        }
      }
    } catch (_) {}

    // 針對 Klipy 頁面若被全頁驗證擋下，嘗試透過搜尋索引反查該 slug 動圖
    final uri = Uri.tryParse(url);
    if (uri != null && uri.host.contains('klipy.com')) {
      final slug = uri.pathSegments.isNotEmpty ? uri.pathSegments.last : '';
      final keyword =
          slug.replaceAll(RegExp(r'-\d+$'), '').replaceAll('-', ' ');
      if (keyword.isNotEmpty) {
        for (final bq in [
          'site:klipy.com $keyword gif',
          '$keyword klipy gif',
        ]) {
          final bingUri = Uri.https('www.bing.com', '/images/async', {
            'q': bq,
            'count': '5',
            'qft': '+filterui:photo-animatedgif',
          });
          try {
            final bResp = await http.get(bingUri, headers: {
              'User-Agent':
                  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            }).timeout(const Duration(seconds: 6));
            final m = RegExp(
                    r'murl&quot;:&quot;(https?://[^&]+?\.(?:gif|webp))&quot;')
                .firstMatch(utf8.decode(bResp.bodyBytes));
            if (m != null) return m.group(1)!;
          } catch (_) {}
        }
      }
    }

    return url;
  }

  Future<String?> _uploadBytesToSupabase(
      Uint8List bytes, String fileName, String contentType) async {
    if (_supabaseUrl.contains('你的專案ID')) return null;
    try {
      final uploadUrl = Uri.parse(
          '$_supabaseUrl/storage/v1/object/$_supabaseBucket/$fileName');
      final response = await http
          .post(
            uploadUrl,
            headers: {
              'Authorization': 'Bearer $_supabaseAnonKey',
              'apikey': _supabaseAnonKey,
              'Content-Type': contentType,
              'x-upsert': 'true',
            },
            body: bytes,
          )
          .timeout(const Duration(seconds: 20));

      if (response.statusCode == 200 || response.statusCode == 201) {
        return '$_supabaseUrl/storage/v1/object/public/$_supabaseBucket/$fileName';
      }
    } catch (_) {}
    return null;
  }

  Future<void> _deleteFromSupabase(String publicUrl) async {
    try {
      final marker = '/object/public/$_supabaseBucket/';
      final idx = publicUrl.indexOf(marker);
      if (idx == -1) return;
      final objectPath = publicUrl.substring(idx + marker.length);
      final deleteUrl = Uri.parse(
          '$_supabaseUrl/storage/v1/object/$_supabaseBucket/$objectPath');
      await http.delete(
        deleteUrl,
        headers: {
          'Authorization': 'Bearer $_supabaseAnonKey',
          'apikey': _supabaseAnonKey,
        },
      );
    } catch (_) {}
  }

  // =========================================================================
  // 動圖全格式嗅探器
  // =========================================================================
  bool _detectAnimatedByBytes(Uint8List bytes) {
    if (bytes.length >= 6) {
      if (bytes[0] == 0x47 &&
          bytes[1] == 0x49 &&
          bytes[2] == 0x46 &&
          bytes[3] == 0x38) {
        return true;
      }
    }
    if (bytes.length >= 12) {
      if (bytes[0] == 0x52 &&
          bytes[1] == 0x49 &&
          bytes[2] == 0x46 &&
          bytes[3] == 0x46 &&
          bytes[8] == 0x57 &&
          bytes[9] == 0x45 &&
          bytes[10] == 0x42 &&
          bytes[11] == 0x50) {
        return true;
      }
      if (bytes[4] == 0x66 &&
          bytes[5] == 0x74 &&
          bytes[6] == 0x79 &&
          bytes[7] == 0x70) {
        return true;
      }
    }
    return false;
  }

  bool _detectAnimatedByUrl(String url) {
    final lower = url.toLowerCase();
    return lower.contains('.gif') ||
        lower.contains('.webp') ||
        lower.contains('.mp4') ||
        lower.contains('.webm') ||
        lower.contains('giphy.com') ||
        lower.contains('tenor.com') ||
        lower.contains('klipy.com');
  }

  // =========================================================================
  // 1. 本機帳號密碼驗證與小簿子隔離儲存
  // =========================================================================
  Future<void> _loadLocalAccounts() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/local_user_accounts.json');
      if (await file.exists()) {
        final data = jsonDecode(await file.readAsString());
        setState(() {
          _registeredAccounts =
              Map<String, String>.from(data['accounts'] ?? {});
          _currentUserAccount = data['activeAccount'];
        });
        if (_currentUserAccount != null) {
          await _loadNotebookForAccount(_currentUserAccount!);
        }
      }
    } catch (_) {}
  }

  Future<void> _saveLocalAccounts() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/local_user_accounts.json');
      await file.writeAsString(jsonEncode({
        'accounts': _registeredAccounts,
        'activeAccount': _currentUserAccount,
      }));
    } catch (_) {}
  }

  Future<File> _getAccountNotebookFile(String account) async {
    final dir = await getApplicationDocumentsDirectory();
    final safeKey = account
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9\u4e00-\u9fff]'), '_');
    return File('${dir.path}/notebook_$safeKey.json');
  }

  Future<void> _loadNotebookForAccount(String account) async {
    try {
      final file = await _getAccountNotebookFile(account);
      if (await file.exists()) {
        final List<dynamic> list = jsonDecode(await file.readAsString());
        setState(() {
          _myNotebookItems = list.map((e) => MediaItem.fromJson(e)).toList();
        });
      } else {
        setState(() => _myNotebookItems = []);
      }
    } catch (_) {
      setState(() => _myNotebookItems = []);
    }
  }

  Future<void> _saveCurrentAccountNotebook() async {
    if (_currentUserAccount == null) return;
    try {
      final file = await _getAccountNotebookFile(_currentUserAccount!);
      await file.writeAsString(
          jsonEncode(_myNotebookItems.map((e) => e.toJson()).toList()));
    } catch (_) {}
  }

  void _showLoginDialog({String? initialHint}) {
    if (_currentUserAccount != null) {
      showDialog(
        context: context,
        builder: (ctx) => AlertDialog(
          title: Text('👤 目前登入：$_currentUserAccount'),
          content: Text(
            '此帳號的小簿子已獨立隔離（目前共 ${_myNotebookItems.length} 筆）。',
          ),
          actions: [
            TextButton.icon(
              icon: const Icon(Icons.logout, color: Colors.redAccent),
              label: const Text('登出帳號',
                  style: TextStyle(color: Colors.redAccent)),
              onPressed: () async {
                setState(() {
                  _currentUserAccount = null;
                  _myNotebookItems = [];
                });
                await _saveLocalAccounts();
                if (!mounted) return;
                Navigator.pop(ctx);
                ScaffoldMessenger.of(context).showSnackBar(
                  const SnackBar(content: Text('🔒 已登出帳號，小簿子已上鎖')),
                );
              },
            ),
            FilledButton(
              onPressed: () => Navigator.pop(ctx),
              child: const Text('關閉'),
            ),
          ],
        ),
      );
      return;
    }

    final accCtrl = TextEditingController();
    final passCtrl = TextEditingController();
    bool isRegisterMode = _registeredAccounts.isEmpty;
    String dialogError = initialHint ?? '';

    Future<void> submitAuth(
        StateSetter setDialogState, BuildContext ctx) async {
      final acc = accCtrl.text.trim();
      final pass = passCtrl.text.trim();

      if (acc.isEmpty || pass.length < 4) {
        setDialogState(() => dialogError = '⚠️ 請輸入帳號名稱與至少 4 碼密碼！');
        return;
      }

      if (isRegisterMode) {
        if (_registeredAccounts.containsKey(acc)) {
          setDialogState(() => dialogError = '⚠️ 此帳號已存在，請直接切換登入！');
          return;
        }
        _registeredAccounts[acc] = pass;
      } else {
        if (!_registeredAccounts.containsKey(acc)) {
          setDialogState(() => dialogError = '⚠️ 查無此帳號，請先點「註冊新帳號」！');
          return;
        }
        if (_registeredAccounts[acc] != pass) {
          setDialogState(() => dialogError = '❌ 密碼錯誤！');
          return;
        }
      }

      setState(() => _currentUserAccount = acc);
      await _saveLocalAccounts();
      await _loadNotebookForAccount(acc);
      if (!mounted) return;
      Navigator.pop(ctx);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('✅ 登入成功！目前使用者：$acc')),
      );
    }

    showDialog(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDialogState) => AlertDialog(
          title: Text(isRegisterMode ? '📝 建立新帳號與密碼' : '🔑 帳號密碼登入'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                '提示：帳號與小簿子清單儲存在此電腦本機（圖片本體同步至雲端圖床）；關閉軟體會自動保留登入狀態。',
                style: TextStyle(fontSize: 12, color: Colors.grey),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: accCtrl,
                autofocus: true,
                textInputAction: TextInputAction.next,
                decoration: const InputDecoration(
                  labelText: '帳號名稱',
                  prefixIcon: Icon(Icons.person),
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: passCtrl,
                obscureText: true,
                textInputAction: TextInputAction.done,
                onSubmitted: (_) => submitAuth(setDialogState, ctx),
                decoration: const InputDecoration(
                  labelText: '密碼（至少 4 碼）',
                  prefixIcon: Icon(Icons.lock),
                  border: OutlineInputBorder(),
                ),
              ),
              if (dialogError.isNotEmpty) ...[
                const SizedBox(height: 8),
                Text(
                  dialogError,
                  style: const TextStyle(color: Colors.redAccent, fontSize: 12),
                ),
              ],
              const SizedBox(height: 8),
              TextButton(
                onPressed: () {
                  setDialogState(() {
                    isRegisterMode = !isRegisterMode;
                    dialogError = '';
                  });
                },
                child: Text(
                  isRegisterMode ? '已經有帳號了？點此切換登入' : '還沒建立帳號？點此註冊新帳號',
                  style: const TextStyle(fontSize: 12),
                ),
              ),
            ],
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: () => submitAuth(setDialogState, ctx),
              child: Text(isRegisterMode ? '註冊並登入' : '登入'),
            ),
          ],
        ),
      ),
    );
  }

  // =========================================================================
  // 2. 雲端抓圖與音效引擎（透過 /api/web/search 自動語系路由）
  // =========================================================================
  Future<bool> _fetchFromBackendWebSearch({
    required String query,
    required String type,
    required bool aiRerank,
    required List<MediaItem> targetList,
    required Set<String> loadedIds,
    required int maxLimit,
  }) async {
    try {
      final uri = Uri.parse('$_ragBaseUrl/api/web/search').replace(
        queryParameters: {
          'q': query,
          'type': type,
          'ai_rerank': aiRerank ? 'true' : 'false',
          'priority': _preferPrivateLibrary ? 'private' : 'web',
        },
      );
      final resp = await http.get(uri).timeout(const Duration(seconds: 40));
      if (resp.statusCode != 200) return false;

      final data = jsonDecode(utf8.decode(resp.bodyBytes));
      final String lang = (data['language'] ?? '').toString();
      final String routeHint = (data['route_hint'] ?? '').toString().trim();
      final List<dynamic> expKws = data['expanded_keywords'] ?? [];
      final List<dynamic> list = data['results'] ?? [];

      if (routeHint.isNotEmpty) {
        _webAiStatusHint = expKws.isNotEmpty
            ? '$routeHint（${expKws.map((e) => e.toString()).join(' / ')}）'
            : routeHint;
      } else if (aiRerank && expKws.isNotEmpty) {
        _webAiStatusHint =
            '[$lang] 語意擴展：${expKws.map((e) => e.toString()).join(' / ')}';
      }

      for (final raw in list) {
        if (targetList.length >= maxLimit) break;
        final String url =
            _normalizeBackendAssetUrl((raw['url'] ?? '').toString().trim());
        final String fullUrl = _normalizeBackendAssetUrl(
            (raw['full_url'] ?? url).toString().trim());
        final String thumbUrl = _normalizeBackendAssetUrl(
            (raw['thumbnail_url'] ?? url).toString().trim());
        if (url.isEmpty ||
            url.toLowerCase().startsWith('data:') ||
            (!url.startsWith('http://') && !url.startsWith('https://')) ||
            _brokenUrls.contains(url) ||
            loadedIds.contains(url)) {
          continue;
        }
        final String title = (raw['title'] ?? query).toString();
        final String source = (raw['source'] ?? lang).toString();
        final String reason = (raw['match_reason'] ?? '').toString();
        final bool isAnim = raw['is_animated'] == true ||
            type == 'gif' ||
            _detectAnimatedByUrl(fullUrl);

        loadedIds.add(url);
        if (thumbUrl.startsWith('http') &&
            !thumbUrl.toLowerCase().startsWith('data:')) {
          _webThumbnailUrls[url] = thumbUrl;
          _webThumbnailUrls[fullUrl] = thumbUrl;
        }
        if (reason.isNotEmpty) {
          _webAiMatchReasons[url] = reason;
        }
        targetList.add(MediaItem(
          id: fullUrl.isNotEmpty ? fullUrl : url,
          title: title,
          url: url,
          fullUrl: fullUrl.isNotEmpty ? fullUrl : url,
          thumbnailUrl: thumbUrl.isNotEmpty ? thumbUrl : url,
          sourceName: source,
          isAnimated: isAnim,
        ));
      }
      return targetList.isNotEmpty;
    } catch (_) {
      return false;
    }
  }

  Future<void> _fetchMemesByKeyword({required bool isRefresh}) async {
    final String userTyped = _searchQuery.trim();
    if (userTyped.isEmpty) {
      if (mounted) {
        setState(() {
          _isMemeLoading = false;
          _isMemeLoadingMore = false;
          _memes.clear();
          _loadedMemeIds.clear();
          _memeOffset = 0;
          _webAiMatchReasons.clear();
          _webAiStatusHint = '';
        });
      }
      return;
    }
    if (isRefresh) {
      setState(() {
        _isMemeLoading = true;
        _memes.clear();
        _loadedMemeIds.clear();
        _memeOffset = 0;
        _webAiMatchReasons.clear();
        _webAiStatusHint = '';
      });
    } else {
      setState(() => _isMemeLoadingMore = true);
    }

    try {
      final String queryToSend = userTyped;

      if (isRefresh) {
        final ok = await _fetchFromBackendWebSearch(
          query: queryToSend,
          type: 'all',
          aiRerank: userTyped.isNotEmpty && _enableWebAiSearch,
          targetList: _memes,
          loadedIds: _loadedMemeIds,
          maxLimit: 24,
        );
        if (ok) {
          _prependSessionTeachMissMatches(
            query: queryToSend,
            targetList: _memes,
            loadedIds: _loadedMemeIds,
            gifOnly: false,
          );
          _memeOffset += 24;
          return;
        }
      }

      // 後端離線或分頁載入備援：原封不動傳遞查詢詞
      final batch = await _fetchBingCandidates(
        queryStr: queryToSend,
        offset: _memeOffset,
        count: 24,
        fallbackTitle: queryToSend,
        sourceName: '網路搜尋',
        forceAnimated: false,
      );
      for (final candidate in batch) {
        if (_loadedMemeIds.contains(candidate.url)) continue;
        _loadedMemeIds.add(candidate.url);
        _memes.add(candidate);
      }
      if (isRefresh) {
        _prependSessionTeachMissMatches(
          query: queryToSend,
          targetList: _memes,
          loadedIds: _loadedMemeIds,
          gifOnly: false,
        );
      }
      _memeOffset += 24;
    } catch (_) {
    } finally {
      if (mounted) {
        setState(() {
          _isMemeLoading = false;
          _isMemeLoadingMore = false;
        });
      }
    }
  }

  Future<void> _fetchAnimationsByKeyword({required bool isRefresh}) async {
    final String userTyped = _searchQuery.trim();
    if (userTyped.isEmpty) {
      if (mounted) {
        setState(() {
          _isGifLoading = false;
          _isGifLoadingMore = false;
          _gifs.clear();
          _loadedGifIds.clear();
          _gifOffset = 0;
          _webAiMatchReasons.clear();
          _webAiStatusHint = '';
        });
      }
      return;
    }
    if (isRefresh) {
      setState(() {
        _isGifLoading = true;
        _gifs.clear();
        _loadedGifIds.clear();
        _gifOffset = 0;
        _webAiMatchReasons.clear();
        _webAiStatusHint = '';
      });
    } else {
      if (_gifs.length >= _maxGifDisplayCount) return;
      setState(() => _isGifLoadingMore = true);
    }

    try {
      final String queryToSend = userTyped;

      if (isRefresh) {
        final ok = await _fetchFromBackendWebSearch(
          query: queryToSend,
          type: 'gif',
          aiRerank: userTyped.isNotEmpty && _enableWebAiSearch,
          targetList: _gifs,
          loadedIds: _loadedGifIds,
          maxLimit: _maxGifDisplayCount,
        );
        if (ok) {
          _prependSessionTeachMissMatches(
            query: queryToSend,
            targetList: _gifs,
            loadedIds: _loadedGifIds,
            gifOnly: true,
          );
          _gifOffset += _maxGifDisplayCount;
          return;
        }
      }

      final batch = await _fetchBingCandidates(
        queryStr: queryToSend,
        offset: _gifOffset,
        count: _maxGifDisplayCount,
        fallbackTitle: queryToSend,
        sourceName: 'GIF 動圖',
        forceAnimated: true,
        extraParams: const {'qft': '+filterui:photo-animatedgif'},
      );
      for (final candidate in batch) {
        if (_gifs.length >= _maxGifDisplayCount) break;
        if (_loadedGifIds.contains(candidate.url)) continue;
        _loadedGifIds.add(candidate.url);
        _gifs.add(candidate);
      }
      _gifOffset += _maxGifDisplayCount;
    } catch (_) {
    } finally {
      if (mounted) {
        setState(() {
          _isGifLoading = false;
          _isGifLoadingMore = false;
        });
      }
    }
  }

  Future<void> _fetchAudios({required bool isRefresh}) async {
    if (isRefresh) {
      setState(() {
        _isAudioLoading = true;
        _audios.clear();
        _loadedAudioIds.clear();
        _audioPage = 1;
      });
    } else {
      setState(() => _isAudioLoadingMore = true);
    }

    try {
      final Map<String, String> catToQuery = {
        '全部': '',
        '經典BGM': 'song',
        '綜藝音效': 'cartoon',
        '戲劇震驚': 'dramatic',
        '動漫遊戲': 'anime',
      };
      final q = _searchQuery.trim();
      final catQuery = catToQuery[_selectedAudioCategory] ?? '';

      // 優先合併個人收藏中的本地／雲端音效
      if (isRefresh) {
        final qLower = q.toLowerCase();
        for (final savedAudio in _myNotebookItems.where((e) => e.isAudio)) {
          if (qLower.isEmpty ||
              savedAudio.title.toLowerCase().contains(qLower) ||
              savedAudio.tags.any((t) => t.toLowerCase().contains(qLower))) {
            if (_loadedAudioIds.add(savedAudio.id)) {
              _audios.add(savedAudio);
            }
          }
        }
      }

      // 透過 MemeRAG 後端 /api/sounds/search 即時檢索 Myinstants 公開音效庫（8 秒超時保護）
      bool loadedFromBackend = false;
      try {
        final backendUri = Uri.parse('$_ragBaseUrl/api/sounds/search').replace(
          queryParameters: {
            if (q.isNotEmpty) 'q': q,
            if (catQuery.isNotEmpty) 'category': catQuery,
            'page': '$_audioPage',
          },
        );
        final resp =
            await http.get(backendUri).timeout(const Duration(seconds: 8));
        if (resp.statusCode == 200) {
          final data = jsonDecode(utf8.decode(resp.bodyBytes));
          final results = data['results'] as List<dynamic>? ?? [];
          for (final item in results) {
            final id = (item['id'] ?? '').toString();
            final name = (item['title'] ?? '').toString();
            final soundUrl =
                (item['mp3_url'] ?? item['url'] ?? '').toString();
            if (id.isEmpty ||
                soundUrl.isEmpty ||
                _loadedAudioIds.contains(id)) {
              continue;
            }
            _loadedAudioIds.add(id);
            _audios.add(MediaItem(
              id: id,
              title: name.isNotEmpty ? name : '迷因音效',
              url: soundUrl,
              sourceName:
                  (item['sourceName'] ?? item['source'] ?? 'Myinstants')
                      .toString(),
              tags: [_selectedAudioCategory],
              isAudio: true,
            ));
          }
          _audioPage++;
          loadedFromBackend = true;
        }
      } catch (_) {}

      // 若後端離線，直接備援抓取 Myinstants 公開網頁 HTML
      if (!loadedFromBackend) {
        final effectiveQ = q.isNotEmpty ? q : catQuery;
        final fallbackUri = effectiveQ.isEmpty
            ? Uri.parse('https://www.myinstants.com/en/index/tw/?page=$_audioPage')
            : Uri.parse('https://www.myinstants.com/en/search/').replace(
                queryParameters: {'name': effectiveQ, 'page': '$_audioPage'},
              );
        final response = await http.get(fallbackUri, headers: {
          'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
        }).timeout(const Duration(seconds: 8));
        if (response.statusCode == 200) {
          final html = utf8.decode(response.bodyBytes, allowMalformed: true);
          final playRegex = RegExp(
            r'''play\('([^']+\.(?:mp3|wav))'[^)]*\).*?class="instant-link[^"]*"[^>]*>([^<]+)<''',
            dotAll: true,
          );
          for (final match in playRegex.allMatches(html)) {
            var soundPath = match.group(1) ?? '';
            final title = (match.group(2) ?? '').trim();
            if (soundPath.isEmpty) continue;
            final soundUrl = soundPath.startsWith('http')
                ? soundPath
                : 'https://www.myinstants.com$soundPath';
            final id = 'mi_${soundUrl.hashCode}';
            if (_loadedAudioIds.contains(id)) continue;
            _loadedAudioIds.add(id);
            _audios.add(MediaItem(
              id: id,
              title: title.isNotEmpty ? title : '迷因音效',
              url: soundUrl,
              sourceName: 'Myinstants',
              tags: [_selectedAudioCategory],
              isAudio: true,
            ));
          }
          _audioPage++;
        }
      }
    } catch (_) {
    } finally {
      if (mounted) {
        setState(() {
          _isAudioLoading = false;
          _isAudioLoadingMore = false;
        });
      }
    }
  }

  void _triggerKeywordFetch() {
    if (_currentTabIndex == 0) {
      _fetchMemesByKeyword(isRefresh: true);
    } else if (_currentTabIndex == 1) {
      _fetchAnimationsByKeyword(isRefresh: true);
    } else if (_currentTabIndex == 2) {
      _fetchAudios(isRefresh: true);
    } else {
      if (_searchQuery.trim().isNotEmpty) {
        _searchWithMemeRag(_searchQuery);
      } else {
        setState(() => _aiSearchResults = []);
      }
    }
  }

  // =========================================================================
  // 3. 全格式動圖抽取與多標籤收錄
  // =========================================================================
  Future<ClipboardReader> _readClipboardWithRetry(
      SystemClipboard clipboard) async {
    const delays = [80, 140, 220, 320, 450];
    Object? lastErr;
    for (int i = 0; i <= delays.length; i++) {
      try {
        return await clipboard.read();
      } catch (e) {
        lastErr = e;
        if (i < delays.length) {
          await Future.delayed(Duration(milliseconds: delays[i]));
        }
      }
    }
    final errStr = '$lastErr';
    if (errStr.contains('0x800401D0') || errStr.contains('OpenClipboard')) {
      throw Exception('剪貼簿正被其他程式（如瀏覽器、截圖工具或遠端桌面）暫時佔用鎖定，請稍候 1 秒再按一次貼上');
    }
    throw Exception('$lastErr');
  }

  Future<void> _writeClipboardWithRetry(
      SystemClipboard clipboard, DataWriterItem writerItem) async {
    const delays = [80, 140, 220, 320, 450];
    Object? lastErr;
    for (int i = 0; i <= delays.length; i++) {
      try {
        await clipboard.write([writerItem]);
        return;
      } catch (e) {
        lastErr = e;
        if (i < delays.length) {
          await Future.delayed(Duration(milliseconds: delays[i]));
        }
      }
    }
    final errStr = '$lastErr';
    if (errStr.contains('0x800401D0') || errStr.contains('OpenClipboard')) {
      throw Exception('剪貼簿正被其他程式佔用鎖定，請稍候 1 秒再點擊複製');
    }
    throw Exception('$lastErr');
  }

  Future<void> _pasteFromClipboardToNotebook() async {
    if (_currentUserAccount == null) {
      _showLoginDialog(initialHint: '⚠️ 請先登入小簿子帳號，才能使用萬能貼上收錄！');
      return;
    }

    try {
      final clipboard = SystemClipboard.instance;
      if (clipboard == null) throw Exception('不支援剪貼簿讀取');
      final reader = await _readClipboardWithRetry(clipboard);

      // 【第 1 順位】純文字網址
      if (reader.canProvide(Formats.plainText)) {
        final pastedText =
            (await reader.readValue(Formats.plainText) ?? '').trim();

        if (pastedText.contains('threads.net/') ||
            pastedText.contains('threads.com/')) {
          await _extractCloudMediaFromThreads(pastedText);
          return;
        }

        if (pastedText.startsWith('http') || pastedText.startsWith('blob:')) {
          String cleanUrl = _unwrapMetaAndCleanUrl(pastedText);
          cleanUrl = await _resolveWebPageToDirectMediaUrl(cleanUrl);

          // 防止將需要 JS 驗證的網頁網址誤存進小簿子
          if (cleanUrl.contains('klipy.com/gifs/') ||
              cleanUrl.contains('tenor.com/view/')) {
            if (!mounted) return;
            ScaffoldMessenger.of(context).showSnackBar(
              const SnackBar(
                content: Text(
                    '⚠️ 該網站啟用防爬蟲保護，請在瀏覽器對著動圖按右鍵選「複製圖片」或「複製圖片位址」再貼上！'),
                duration: Duration(seconds: 4),
              ),
            );
            return;
          }

          final lower = cleanUrl.toLowerCase();
          final isAudioUrl = lower.contains('.mp3') ||
              lower.contains('.wav') ||
              lower.contains('.m4a') ||
              lower.contains('.ogg');
          bool isAnimUrl = _detectAnimatedByUrl(cleanUrl);

          if (!isAudioUrl && !isAnimUrl) {
            try {
              final head = await http
                  .head(Uri.parse(cleanUrl))
                  .timeout(const Duration(seconds: 4));
              final ct = (head.headers['content-type'] ?? '').toLowerCase();
              if (ct.contains('text/html') || ct.contains('application/xhtml')) {
                if (!mounted) return;
                ScaffoldMessenger.of(context).showSnackBar(
                  const SnackBar(
                    content: Text(
                        '⚠️ 此連結是一般網頁而非圖片或影片，請改用「複製圖片位址」或直接複製圖片本體'),
                    duration: Duration(seconds: 4),
                  ),
                );
                return;
              }
              if (ct.contains('gif') ||
                  ct.contains('webp') ||
                  ct.contains('video/mp4')) {
                isAnimUrl = true;
              }
            } catch (_) {}
          }

          await _saveCloudUrlToNotebook(
            cleanUrl,
            isAudioUrl
                ? '網路聲音收藏'
                : (isAnimUrl ? '雲端動圖 (已抽取動畫本體)' : '雲端圖片收藏'),
            isAudio: isAudioUrl,
            isAnimated: isAnimUrl,
          );
          return;
        }
      }

      // 【第 2 順位】HTML 標籤內嵌媒體
      if (reader.canProvide(Formats.htmlText)) {
        final htmlStr = await reader.readValue(Formats.htmlText) ?? '';

        final vidMatch =
            RegExp(r'<video[^>]+src="([^"]+)"', caseSensitive: false)
                .firstMatch(htmlStr);
        final extractedVidUrl = vidMatch?.group(1)?.replaceAll('&amp;', '&');
        if (extractedVidUrl != null && extractedVidUrl.startsWith('http')) {
          await _saveCloudUrlToNotebook(
            _unwrapMetaAndCleanUrl(extractedVidUrl),
            '對話框動圖 (MP4 動畫本體)',
            isAudio: false,
            isAnimated: true,
          );
          return;
        }

        final imgMatch =
            RegExp(r'<img[^>]+src="([^"]+)"', caseSensitive: false)
                .firstMatch(htmlStr);
        final extractedImgUrl = imgMatch?.group(1)?.replaceAll('&amp;', '&');
        if (extractedImgUrl != null && extractedImgUrl.startsWith('http')) {
          final cleanImgUrl = _unwrapMetaAndCleanUrl(extractedImgUrl);
          final isAnim = _detectAnimatedByUrl(cleanImgUrl);
          await _saveCloudUrlToNotebook(
            cleanImgUrl,
            isAnim ? '對話框動圖 (至多1秒)' : '對話框圖片',
            isAudio: false,
            isAnimated: isAnim,
          );
          return;
        }
      }

      // 【第 3 順位】本機檔案
      if (reader.canProvide(Formats.fileUri)) {
        final fileUri = await reader.readValue(Formats.fileUri);
        if (fileUri != null) {
          final file = File.fromUri(fileUri);
          if (await file.exists()) {
            final lower = file.path.toLowerCase();
            final isAudio = lower.endsWith('.mp3') ||
                lower.endsWith('.wav') ||
                lower.endsWith('.m4a');
            Uint8List bytes = await file.readAsBytes();
            final isAnim = !isAudio &&
                (_detectAnimatedByUrl(lower) || _detectAnimatedByBytes(bytes));
            final isImg = !isAudio &&
                !isAnim &&
                (lower.endsWith('.png') ||
                    lower.endsWith('.jpg') ||
                    lower.endsWith('.jpeg'));

            if (isAudio || isAnim || isImg) {
              if (isAnim && bytes.length > 1500000) {
                bytes = bytes.sublist(0, 1500000);
              }
              await _saveDeviceLocalMediaToNotebook(
                bytes: bytes,
                ext: lower.split('.').last,
                isAudio: isAudio,
                isAnimated: isAnim,
                isScreenshot: false,
                defaultTitle: file.uri.pathSegments.last,
              );
              return;
            }
          }
        }
      }

      // 【第 4 順位】剪貼簿二進位點陣圖
      Uint8List? imageBytes;
      String ext = 'png';
      bool isAnimBinary = false;

      if (reader.canProvide(Formats.gif)) {
        imageBytes = await _readFormatBytes(reader, Formats.gif);
        ext = 'gif';
        isAnimBinary = true;
      } else if (reader.canProvide(Formats.webp)) {
        imageBytes = await _readFormatBytes(reader, Formats.webp);
        ext = 'webp';
        isAnimBinary = true;
      } else if (reader.canProvide(Formats.png)) {
        imageBytes = await _readFormatBytes(reader, Formats.png);
        if (imageBytes != null && _detectAnimatedByBytes(imageBytes)) {
          ext = 'gif';
          isAnimBinary = true;
        }
      } else if (reader.canProvide(Formats.jpeg)) {
        imageBytes = await _readFormatBytes(reader, Formats.jpeg);
        ext = 'jpg';
      }

      if (imageBytes != null && imageBytes.isNotEmpty) {
        await _saveDeviceLocalMediaToNotebook(
          bytes: imageBytes,
          ext: ext,
          isAudio: false,
          isAnimated: isAnimBinary,
          isScreenshot: !isAnimBinary,
          defaultTitle: isAnimBinary ? '剪貼簿動圖 (至多1秒)' : '裝置截圖',
        );
        return;
      }

      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
            content: Text(
                '⚠️ 剪貼簿無可收錄內容！支援貼上：動圖(GIF/WebP/MP4)、聲音、圖片、Threads 連結或截圖')),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('⚠️ 貼上失敗：$e')));
    }
  }

  /// 支援多標籤輸入＋背景 Gemini 視覺辨識的雲端網址收錄對話框
  Future<void> _saveCloudUrlToNotebook(
    String mediaUrl,
    String defaultTitle, {
    required bool isAudio,
    required bool isAnimated,
  }) async {
    if (!mounted) return;
    final titleCtrl = TextEditingController(text: defaultTitle);
    final tagCtrl = TextEditingController();
    final List<String> presetTags = ['爆笑', '敷衍', '貓咪', '動漫', '問號', '生氣', '可愛'];

    final bool? ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(isAudio
            ? '🎵 收錄雲端聲音到小簿子'
            : (isAnimated ? '🎞️ 已抽取出動圖本體！收錄至小簿子' : '☁️ 收錄雲端圖片到小簿子')),
        content: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Center(
                child: isAudio
                    ? const Icon(Icons.audiotrack,
                        size: 64, color: Colors.deepOrange)
                    : (mediaUrl.toLowerCase().contains('.mp4')
                        ? const Column(
                            children: [
                              Icon(Icons.movie_filter,
                                  size: 64, color: Colors.cyanAccent),
                              SizedBox(height: 6),
                              Text('已抽取出原始 MP4 動態短片連結',
                                  style: TextStyle(fontSize: 12)),
                            ],
                          )
                        : Image.network(
                            mediaUrl,
                            height: 130,
                            cacheWidth: 320,
                            fit: BoxFit.contain,
                            errorBuilder: (_, __, ___) => const Icon(
                                Icons.image,
                                size: 64,
                                color: Colors.orange),
                          )),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: titleCtrl,
                autofocus: true,
                decoration: const InputDecoration(
                  labelText: '梗圖名稱',
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: tagCtrl,
                decoration: const InputDecoration(
                  labelText: '自訂標籤（空白或逗號分隔）',
                  prefixIcon: Icon(Icons.tag),
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 4,
                children: presetTags.map((t) {
                  return ActionChip(
                    label: Text('#$t', style: const TextStyle(fontSize: 11)),
                    onPressed: () {
                      final current = tagCtrl.text.trim();
                      if (!current.contains(t)) {
                        tagCtrl.text = current.isEmpty ? t : '$current $t';
                      }
                    },
                  );
                }).toList(),
              ),
            ],
          ),
        ),
        actions: [
          TextButton(
              onPressed: () => Navigator.pop(ctx, false),
              child: const Text('取消')),
          FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('存入小簿子')),
        ],
      ),
    );

    if (ok != true) return;
    final List<String> parsedTags = tagCtrl.text
        .split(RegExp(r'[\s,，#]+'))
        .map((e) => e.trim())
        .where((e) => e.isNotEmpty)
        .toSet()
        .toList();

    final finalTitle =
        titleCtrl.text.trim().isEmpty ? defaultTitle : titleCtrl.text.trim();
    final String newId = 'cloud_${DateTime.now().millisecondsSinceEpoch}';

    setState(() {
      _myNotebookItems.insert(
        0,
        MediaItem(
          id: newId,
          title: finalTitle,
          url: mediaUrl,
          sourceName: isAudio ? '雲端聲音' : (isAnimated ? '雲端動圖' : '雲端圖片'),
          tags: parsedTags,
          isLocalFile: false,
          isAudio: isAudio,
          isAnimated: isAnimated,
        ),
      );
    });
    await _saveCurrentAccountNotebook();

    // 背景下載圖片並觸發 Gemini 視覺模型辨識人物與情境，同時同步 Python MemeRAG
    if (!isAudio && !mediaUrl.toLowerCase().contains('.mp4')) {
      unawaited(() async {
        try {
          final uri = Uri.parse(mediaUrl);
          final imgResp = await http.get(uri, headers: {
            'User-Agent':
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': '${uri.scheme}://${uri.host}/',
          }).timeout(const Duration(seconds: 10));
          if (imgResp.statusCode == 200 && imgResp.bodyBytes.isNotEmpty) {
            final mime = mediaUrl.toLowerCase().contains('.gif')
                ? 'image/gif'
                : 'image/png';
            unawaited(_syncBytesToMemeRag(
              imgResp.bodyBytes,
              filename: '$newId.gif',
              publicUrl: mediaUrl,
              userHint: '$finalTitle ${parsedTags.join(" ")}',
            ));
            _enrichNotebookItemWithGeminiVision(newId, imgResp.bodyBytes, mime);
          }
        } catch (_) {}
      }());
    }

    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
          content: Text(isAnimated
              ? '🎞️ 已收錄並啟動 AI 畫面人物與情境分析！'
              : '✅ 已收錄至雲端小簿子！')),
    );
  }

  /// 支援多標籤輸入的本地/二進位媒體收錄與 Supabase 雲端直傳
  Future<void> _saveDeviceLocalMediaToNotebook({
    required Uint8List bytes,
    required String ext,
    required bool isAudio,
    required bool isAnimated,
    required bool isScreenshot,
    required String defaultTitle,
  }) async {
    if (!mounted) return;
    final titleController = TextEditingController(text: defaultTitle);
    final tagController = TextEditingController();
    final List<String> presetTags = ['爆笑', '敷衍', '貓咪', '動漫', '問號', '生氣', '可愛'];

    final bool? confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(isAudio
            ? '🎵 收錄聲音到雲端小簿子'
            : (isAnimated ? '🎞️ 辨識為動圖！上傳雲端' : '📸 收錄圖片/截圖到雲端')),
        content: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Center(
                child: isAudio
                    ? const Icon(Icons.audio_file,
                        size: 64, color: Colors.deepOrange)
                    : (ext == 'mp4'
                        ? const Icon(Icons.movie_filter,
                            size: 64, color: Colors.cyanAccent)
                        : Image.memory(
                            bytes,
                            height: 130,
                            cacheWidth: 320,
                            fit: BoxFit.contain,
                            errorBuilder: (_, __, ___) => const Icon(
                              Icons.broken_image_outlined,
                              size: 64,
                              color: Colors.orange,
                            ),
                          )),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: titleController,
                autofocus: true,
                decoration: const InputDecoration(
                  labelText: '梗圖名稱',
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: tagController,
                decoration: const InputDecoration(
                  labelText: '自訂標籤（用空白或逗號分隔，如：奶龍 鼓掌）',
                  prefixIcon: Icon(Icons.tag),
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 4,
                children: presetTags.map((t) {
                  return ActionChip(
                    label: Text('#$t', style: const TextStyle(fontSize: 11)),
                    onPressed: () {
                      final current = tagController.text.trim();
                      if (!current.contains(t)) {
                        tagController.text =
                            current.isEmpty ? t : '$current $t';
                      }
                    },
                  );
                }).toList(),
              ),
            ],
          ),
        ),
        actions: [
          TextButton(
              onPressed: () => Navigator.pop(ctx, false),
              child: const Text('取消')),
          FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('上傳並存入')),
        ],
      ),
    );
    if (confirmed != true) return;

    final List<String> parsedTags = tagController.text
        .split(RegExp(r'[\s,，#]+'))
        .map((e) => e.trim())
        .where((e) => e.isNotEmpty)
        .toSet()
        .toList();

    final String finalTitle = titleController.text.trim().isEmpty
        ? defaultTitle
        : titleController.text.trim();

    Uint8List finalBytes = bytes;
    String finalExt = ext;
    String mimeType = 'image/png';

    if (isAnimated && ext != 'mp4') {
      finalBytes = _transcodeAnimationToGifInMemory(bytes);
      finalExt = 'gif';
      mimeType = 'image/gif';
    } else if (isAudio) {
      mimeType = ext == 'wav' ? 'audio/wav' : 'audio/mpeg';
    } else if (ext == 'mp4') {
      mimeType = 'video/mp4';
    } else if (ext == 'jpg' || ext == 'jpeg') {
      mimeType = 'image/jpeg';
    }

    final String id = 'meme_${DateTime.now().millisecondsSinceEpoch}';
    final String cloudFileName =
        '${_currentUserAccount ?? "guest"}/$id.$finalExt';

    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('☁️ 正在上傳至 Supabase 雲端並進行 AI 視覺解析...')),
      );
    }

    final String? publicUrl =
        await _uploadBytesToSupabase(finalBytes, cloudFileName, mimeType);

    if (publicUrl != null) {
      if (!isAudio) {
        final hintWithTags = '$finalTitle ${parsedTags.join(" ")}'.trim();
        unawaited(_syncBytesToMemeRag(
          finalBytes,
          filename: '$id.$finalExt',
          publicUrl: publicUrl,
          userHint: hintWithTags,
        ));
      }

      setState(() {
        _myNotebookItems.insert(
          0,
          MediaItem(
            id: id,
            title: finalTitle,
            url: publicUrl,
            sourceName: isAnimated ? 'Supabase 雲端動圖' : 'Supabase 雲端媒體',
            tags: parsedTags,
            isLocalFile: false,
            isAudio: isAudio,
            isAnimated: isAnimated,
          ),
        );
      });
      await _saveCurrentAccountNotebook();

      if (!isAudio && finalExt != 'mp4') {
        _enrichNotebookItemWithGeminiVision(id, finalBytes, mimeType);
        unawaited(_triggerReverseImageDistillInBackground(
          id,
          finalBytes,
          mimeType,
          '$finalTitle ${parsedTags.join(" ")}'.trim(),
          publicUrl: publicUrl,
        ));
      }

      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
            content: Text('✅ 已上傳雲端並建立 AI 人物情境索引！可直接拖進 LINE 或點擊複製')),
      );
      return;
    }

    // 退回本機儲存備援
    final dir = await getApplicationDocumentsDirectory();
    final mediaDir = Directory('${dir.path}/saved_notebook_media');
    if (!await mediaDir.exists()) await mediaDir.create(recursive: true);
    final File savedFile = File('${mediaDir.path}/$id.$finalExt');
    await savedFile.writeAsBytes(finalBytes);

    if (!isAudio) {
      final hintWithTags = '$finalTitle ${parsedTags.join(" ")}'.trim();
      unawaited(_syncFileToMemeRag(savedFile, userHint: hintWithTags));
    }

    setState(() {
      _myNotebookItems.insert(
        0,
        MediaItem(
          id: id,
          title: finalTitle,
          url: savedFile.path,
          sourceName: '本機備援儲存',
          tags: parsedTags,
          isLocalFile: true,
          isAudio: isAudio,
          isAnimated: isAnimated,
        ),
      );
    });
    await _saveCurrentAccountNotebook();

    if (!isAudio && finalExt != 'mp4') {
      _enrichNotebookItemWithGeminiVision(id, finalBytes, mimeType);
      unawaited(_triggerReverseImageDistillInBackground(
        id,
        finalBytes,
        mimeType,
        '$finalTitle ${parsedTags.join(" ")}'.trim(),
        publicUrl: savedFile.path,
      ));
    }
  }

  Future<void> _triggerReverseImageDistillInBackground(
    String mediaId,
    Uint8List imageBytes,
    String mimeType,
    String userHint, {
    String publicUrl = '',
  }) async {
    if (mounted) {
      setState(() {
        _mediaDistillStates[mediaId] = 'pending';
      });
    }
    try {
      final payload = jsonEncode({
        'media_id': mediaId,
        'image_base64': base64Encode(imageBytes),
        'mime_type': mimeType,
        'user_hint': userHint,
        'source_type': 'notebook',
        if (publicUrl.isNotEmpty) 'public_url': publicUrl,
      });

      http.Response? resp;
      for (int attempt = 0; attempt < 2; attempt++) {
        try {
          resp = await http
              .post(
                Uri.parse('$_ragBaseUrl/api/distill-media'),
                headers: {'Content-Type': 'application/json'},
                body: payload,
              )
              .timeout(const Duration(seconds: 8));
          if (resp.statusCode == 202 || resp.statusCode == 200) {
            break;
          }
        } catch (e) {
          if (attempt == 0) {
            await Future.delayed(const Duration(seconds: 2));
          } else {
            debugPrint('[ReverseDistill] silent trigger error: $e');
          }
        }
      }

      if (resp == null || (resp.statusCode != 202 && resp.statusCode != 200)) {
        if (mounted) {
          setState(() {
            _mediaDistillStates.remove(mediaId);
          });
        }
        return;
      }

      // 靜默輪詢後端背景蒸餾狀態（最多約 45 秒）
      for (int poll = 0; poll < 15; poll++) {
        await Future.delayed(const Duration(seconds: 3));
        if (!mounted) return;
        try {
          final statusResp = await http
              .get(Uri.parse(
                  '$_ragBaseUrl/api/distill-media/status?media_id=${Uri.encodeQueryComponent(mediaId)}'))
              .timeout(const Duration(seconds: 4));
          if (statusResp.statusCode == 200) {
            final data = jsonDecode(utf8.decode(statusResp.bodyBytes));
            final status = (data['status'] ?? '').toString();
            if (status == 'done') {
              final ocr = (data['ocr_text'] ?? '').toString().trim();
              final scenarios = (data['scenarios'] as List?)
                      ?.map((e) => e.toString())
                      .where((e) => e.isNotEmpty)
                      .take(2)
                      .toList() ??
                  [];
              final name = (data['canonical_name'] ?? '').toString().trim();
              final vis = (data['visual_description'] ?? '').toString().trim();
              final parts = <String>[];
              if (name.isNotEmpty) parts.add('主題：$name');
              if (ocr.isNotEmpty) parts.add('OCR 台詞：$ocr');
              if (scenarios.isNotEmpty) {
                parts.add('適用情境：${scenarios.join(" / ")}');
              }
              final hiddenTagText = [name, ocr, vis, ...scenarios]
                  .where((e) => e.isNotEmpty && e != '無')
                  .join(' ');
              if (mounted) {
                setState(() {
                  _mediaDistillStates[mediaId] = 'done';
                  _mediaDistillSummaries[mediaId] = parts.isNotEmpty
                      ? parts.join('\n')
                      : 'AI 已完成圖片與情境語意索引';
                  if (hiddenTagText.isNotEmpty) {
                    final nbIdx =
                        _myNotebookItems.indexWhere((e) => e.id == mediaId);
                    if (nbIdx != -1) {
                      final old = _myNotebookItems[nbIdx];
                      final cleaned = old.tags
                          .where((t) => !t.startsWith('AI:'))
                          .toList();
                      cleaned.add('AI:$hiddenTagText');
                      _myNotebookItems[nbIdx] = MediaItem(
                        id: old.id,
                        title: old.title,
                        url: old.url,
                        fullUrl: old.fullUrl,
                        thumbnailUrl: old.thumbnailUrl,
                        sourceName: old.sourceName,
                        tags: cleaned,
                        isLocalFile: old.isLocalFile,
                        isAudio: old.isAudio,
                        isAnimated: old.isAnimated,
                      );
                    }
                  }
                });
                if (hiddenTagText.isNotEmpty) {
                  unawaited(_saveCurrentAccountNotebook());
                }
              }
              return;
            } else if (status == 'error') {
              if (mounted) {
                setState(() {
                  _mediaDistillStates.remove(mediaId);
                });
              }
              return;
            }
          }
        } catch (_) {
          // 靜默忽略單次輪詢錯誤
        }
      }
    } catch (e) {
      debugPrint('[ReverseDistill] background error: $e');
      if (mounted) {
        setState(() {
          _mediaDistillStates.remove(mediaId);
        });
      }
    }
  }

  Widget _buildDistillStatusBadge(String mediaId) {
    final state = _mediaDistillStates[mediaId];
    if (state == 'pending') {
      return Tooltip(
        message: 'AI 正在背景辨識圖片台詞與情境...',
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
          decoration: BoxDecoration(
            color: Colors.black.withValues(alpha: 0.68),
            borderRadius: BorderRadius.circular(6),
            border: Border.all(
                color: Colors.amberAccent.withValues(alpha: 0.45), width: 0.7),
          ),
          child: const Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              SizedBox(
                width: 7,
                height: 7,
                child: CircularProgressIndicator(
                  strokeWidth: 1.5,
                  valueColor: AlwaysStoppedAnimation<Color>(Colors.amberAccent),
                ),
              ),
              SizedBox(width: 4),
              Text(
                'AI 解析中',
                style: TextStyle(fontSize: 8.5, color: Colors.amberAccent),
              ),
            ],
          ),
        ),
      );
    }
    if (state == 'done') {
      final summary =
          _mediaDistillSummaries[mediaId] ?? 'AI 已完成圖片與情境語意索引';
      return Tooltip(
        message: summary,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
          decoration: BoxDecoration(
            color: Colors.black.withValues(alpha: 0.72),
            borderRadius: BorderRadius.circular(6),
            border: Border.all(
                color: Colors.tealAccent.withValues(alpha: 0.5), width: 0.7),
          ),
          child: const Text(
            '✨ AI 已索引',
            style: TextStyle(
              fontSize: 8.5,
              color: Colors.tealAccent,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
      );
    }
    return const SizedBox.shrink();
  }

  Future<void> _teachMissFromClipboard(List<MediaItem> targetList) async {
    final query = _searchQuery.trim();
    if (query.isEmpty || _isTeachingMiss) return;

    try {
      final clipboard = SystemClipboard.instance;
      if (clipboard == null) {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('此裝置不支援系統剪貼簿讀取')),
        );
        return;
      }

      final reader = await _readClipboardWithRetry(clipboard);
      Uint8List? bytes;
      String mimeType = 'image/png';
      String imageUrl = '';

      if (reader.canProvide(Formats.gif)) {
        bytes = await _readFormatBytes(reader, Formats.gif);
        mimeType = 'image/gif';
      } else if (reader.canProvide(Formats.webp)) {
        bytes = await _readFormatBytes(reader, Formats.webp);
        mimeType = 'image/webp';
      } else if (reader.canProvide(Formats.png)) {
        bytes = await _readFormatBytes(reader, Formats.png);
        if (bytes != null && _detectAnimatedByBytes(bytes)) {
          mimeType = 'image/gif';
        } else {
          mimeType = 'image/png';
        }
      } else if (reader.canProvide(Formats.jpeg)) {
        bytes = await _readFormatBytes(reader, Formats.jpeg);
        mimeType = 'image/jpeg';
      } else if (reader.canProvide(Formats.fileUri)) {
        final fileUri = await reader.readValue(Formats.fileUri);
        if (fileUri != null) {
          final file = File.fromUri(fileUri);
          if (await file.exists()) {
            final lower = file.path.toLowerCase();
            if (lower.endsWith('.gif') ||
                lower.endsWith('.webp') ||
                lower.endsWith('.png') ||
                lower.endsWith('.jpg') ||
                lower.endsWith('.jpeg')) {
              bytes = await file.readAsBytes();
              if (lower.endsWith('.gif')) {
                mimeType = 'image/gif';
              } else if (lower.endsWith('.webp')) {
                mimeType = 'image/webp';
              } else if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
                mimeType = 'image/jpeg';
              } else {
                mimeType = 'image/png';
              }
            }
          }
        }
      }

      if ((bytes == null || bytes.isEmpty) &&
          reader.canProvide(Formats.plainText)) {
        final text = (await reader.readValue(Formats.plainText) ?? '').trim();
        if (text.startsWith('http://') || text.startsWith('https://')) {
          imageUrl = _unwrapMetaAndCleanUrl(text);
        }
      }

      if ((bytes == null || bytes.isEmpty) &&
          imageUrl.isEmpty &&
          reader.canProvide(Formats.htmlText)) {
        final htmlStr = await reader.readValue(Formats.htmlText) ?? '';
        final imgMatch =
            RegExp(r'<img[^>]+src="([^"]+)"', caseSensitive: false)
                .firstMatch(htmlStr);
        final extracted = imgMatch?.group(1)?.replaceAll('&amp;', '&') ?? '';
        if (extracted.startsWith('http://') ||
            extracted.startsWith('https://')) {
          imageUrl = _unwrapMetaAndCleanUrl(extracted);
        }
      }

      if ((bytes == null || bytes.isEmpty) && imageUrl.isEmpty) {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('剪貼簿中沒有偵測到圖片（PNG/JPG/GIF/WebP）或圖片網址'),
          ),
        );
        return;
      }

      await _submitTeachMiss(
        targetList: targetList,
        failedQuery: query,
        imageBytes: bytes,
        mimeType: mimeType,
        imageUrl: imageUrl,
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('讀取剪貼簿失敗：$e')),
      );
    }
  }

  Future<void> _teachMissFromFilePicker(List<MediaItem> targetList) async {
    final query = _searchQuery.trim();
    if (query.isEmpty || _isTeachingMiss) return;

    try {
      final result = await Process.run(
        'powershell',
        [
          '-NoProfile',
          '-Command',
          'Add-Type -AssemblyName System.Windows.Forms; '
              '\$owner = New-Object System.Windows.Forms.Form; '
              '\$owner.TopMost = \$true; '
              '\$f = New-Object System.Windows.Forms.OpenFileDialog; '
              '\$f.Filter = "圖片或動圖|*.png;*.jpg;*.jpeg;*.gif;*.webp"; '
              'if (\$f.ShowDialog(\$owner) -eq "OK") { Write-Output \$f.FileName }',
        ],
      );
      final chosenPath = result.stdout.toString().trim();
      if (chosenPath.isEmpty) return;

      final file = File(chosenPath);
      if (!await file.exists()) return;

      final bytes = await file.readAsBytes();
      final lower = chosenPath.toLowerCase();
      String mimeType = 'image/png';
      if (lower.endsWith('.gif')) {
        mimeType = 'image/gif';
      } else if (lower.endsWith('.webp')) {
        mimeType = 'image/webp';
      } else if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
        mimeType = 'image/jpeg';
      }

      await _submitTeachMiss(
        targetList: targetList,
        failedQuery: query,
        imageBytes: bytes,
        mimeType: mimeType,
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('選擇檔案失敗：$e')),
      );
    }
  }

  Future<void> _submitTeachMiss({
    required List<MediaItem> targetList,
    required String failedQuery,
    Uint8List? imageBytes,
    String mimeType = 'image/png',
    String imageUrl = '',
  }) async {
    if (mounted) {
      setState(() {
        _isTeachingMiss = true;
      });
    }

    try {
      final mediaId =
          'miss_${DateTime.now().millisecondsSinceEpoch}_${failedQuery.hashCode.abs()}';
      final isAnim = mimeType.toLowerCase().contains('gif') ||
          mimeType.toLowerCase().contains('webp') ||
          (imageBytes != null && _detectAnimatedByBytes(imageBytes));

      // 1. 若為本機剪貼簿圖片，僅存入獨立的 temp_teach_miss 暫存區（關閉視窗自動刪除，與小簿子完全區隔）
      String localTempPath = '';
      String uploadedCloudUrl = imageUrl;
      if (imageBytes != null && imageBytes.isNotEmpty) {
        String ext = 'png';
        final ml = mimeType.toLowerCase();
        if (ml.contains('gif')) {
          ext = 'gif';
        } else if (ml.contains('webp')) {
          ext = 'webp';
        } else if (ml.contains('jpeg') || ml.contains('jpg')) {
          ext = 'jpg';
        }
        try {
          final tempDir = await _getTeachMissTempDir();
          final tempFile = File('${tempDir.path}/$mediaId.$ext');
          await tempFile.writeAsBytes(imageBytes, flush: true);
          localTempPath = tempFile.path;
        } catch (_) {}

        // 2. 同步上傳至雲端暫存區（Supabase teach_miss_pending）供中心審核與訓練使用
        final cloudUrl = await _uploadBytesToSupabase(
          imageBytes,
          'teach_miss_pending/$mediaId.$ext',
          mimeType,
        );
        if (cloudUrl != null && cloudUrl.isNotEmpty) {
          uploadedCloudUrl = cloudUrl;
        }
      }

      final submitterId = (_currentUserAccount ?? Platform.localHostname).trim();
      final body = <String, dynamic>{
        'failed_query': failedQuery,
        'mime_type': mimeType,
        'submitter_id': submitterId,
        if (uploadedCloudUrl.isNotEmpty) 'image_url': uploadedCloudUrl,
        if (imageBytes != null && imageBytes.isNotEmpty)
          'image_base64': base64Encode(imageBytes),
      };

      final resp = await http
          .post(
            Uri.parse('$_ragBaseUrl/api/teach-miss'),
            headers: {
              'Content-Type': 'application/json',
              'X-Client-Id': submitterId,
            },
            body: jsonEncode(body),
          )
          .timeout(const Duration(seconds: 15));

      final displayUrl =
          localTempPath.isNotEmpty ? localTempPath : uploadedCloudUrl;
      final useLocal = localTempPath.isNotEmpty;

      if (displayUrl.isNotEmpty && mounted) {
        final taughtItem = MediaItem(
          id: mediaId,
          title: failedQuery,
          url: displayUrl,
          fullUrl: uploadedCloudUrl.isNotEmpty ? uploadedCloudUrl : displayUrl,
          thumbnailUrl: displayUrl,
          sourceName: '本次補圖暫存',
          tags: [failedQuery],
          isLocalFile: useLocal,
          isAudio: false,
          isAnimated: isAnim,
        );
        setState(() {
          _sessionTeachMissItems
              .removeWhere((e) => e.id == mediaId || e.url == displayUrl);
          _sessionTeachMissItems.add(taughtItem);
          targetList.removeWhere((e) => e.id == mediaId || e.url == displayUrl);
          targetList.insert(0, taughtItem);
        });
      }

      if (resp.statusCode == 200) {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
                '已記住「$failedQuery」並送交雲端審核佇列，本次使用期間再搜會優先顯示（關閉視窗自動清除暫存）'),
            duration: const Duration(seconds: 4),
          ),
        );
      } else {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('已暫存於本次搜尋，但雲端回傳失敗 (HTTP ${resp.statusCode})')),
        );
      }
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('補圖學習連線失敗：$e')),
      );
    } finally {
      if (mounted) {
        setState(() {
          _isTeachingMiss = false;
        });
      }
    }
  }

  Widget _buildSearchMissStickyBar(List<MediaItem> targetList) {
    final query = _searchQuery.trim();
    if (query.isEmpty) return const SizedBox.shrink();

    return Container(
      width: double.infinity,
      margin: const EdgeInsets.fromLTRB(10, 4, 10, 4),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: Colors.grey.shade900.withValues(alpha: 0.94),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(
          color: Colors.deepOrangeAccent.withValues(alpha: 0.45),
        ),
      ),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 8,
        runSpacing: 6,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.auto_awesome,
                  size: 14, color: Colors.orangeAccent),
              const SizedBox(width: 5),
              ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 180),
                child: Text(
                  '找不到「$query」？',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
                  ),
                ),
              ),
            ],
          ),
          Wrap(
            spacing: 6,
            runSpacing: 4,
            children: [
              FilledButton.icon(
                onPressed: _isTeachingMiss
                    ? null
                    : () => _teachMissFromClipboard(targetList),
                icon: _isTeachingMiss
                    ? const SizedBox(
                        width: 11,
                        height: 11,
                        child: CircularProgressIndicator(strokeWidth: 1.8),
                      )
                    : const Icon(Icons.content_paste_go_rounded, size: 13),
                label: const Text(
                  '從剪貼簿貼圖並教會 AI',
                  style: TextStyle(fontSize: 11),
                ),
                style: FilledButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding:
                      const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
                ),
              ),
              OutlinedButton.icon(
                onPressed: _isTeachingMiss
                    ? null
                    : () => _teachMissFromFilePicker(targetList),
                icon: const Icon(Icons.folder_open_rounded, size: 13),
                label: const Text(
                  '選擇檔案',
                  style: TextStyle(fontSize: 11),
                ),
                style: OutlinedButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding:
                      const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  /// 編輯小簿子項目的名稱與多標籤（保留隱藏 AI 視覺描述）
  Future<void> _editNotebookItemTagsAndTitle(MediaItem item) async {
    final visibleTags = item.tags.where((t) => !t.startsWith('AI:')).toList();
    final aiTags = item.tags.where((t) => t.startsWith('AI:')).toList();

    final titleCtrl = TextEditingController(text: item.title);
    final tagCtrl = TextEditingController(text: visibleTags.join(' '));
    final List<String> presetTags = ['爆笑', '敷衍', '貓咪', '動漫', '問號', '生氣', '可愛'];

    final bool? saved = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('✏️ 編輯名稱與標籤'),
        content: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              TextField(
                controller: titleCtrl,
                decoration: const InputDecoration(
                  labelText: '梗圖名稱',
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: tagCtrl,
                autofocus: true,
                decoration: const InputDecoration(
                  labelText: '標籤（用空白或逗號分隔，刪除文字即可移除標籤）',
                  prefixIcon: Icon(Icons.tag),
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 4,
                children: presetTags.map((t) {
                  return ActionChip(
                    label: Text('#$t', style: const TextStyle(fontSize: 11)),
                    onPressed: () {
                      final currentList = tagCtrl.text
                          .split(RegExp(r'[\s,，#]+'))
                          .where((e) => e.trim().isNotEmpty)
                          .toList();
                      if (!currentList.contains(t)) {
                        currentList.add(t);
                        tagCtrl.text = currentList.join(' ');
                      }
                    },
                  );
                }).toList(),
              ),
              if (aiTags.isNotEmpty) ...[
                const SizedBox(height: 12),
                Text(
                  '🧠 AI 自動視覺辨識：${aiTags.first.replaceFirst('AI:', '')}',
                  style: const TextStyle(fontSize: 11, color: Colors.cyanAccent),
                ),
              ],
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('取消'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('儲存修改'),
          ),
        ],
      ),
    );

    if (saved != true) return;

    final List<String> updatedTags = [
      ...tagCtrl.text
          .split(RegExp(r'[\s,，#]+'))
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .toSet(),
      ...aiTags,
    ];

    final String updatedTitle =
        titleCtrl.text.trim().isEmpty ? item.title : titleCtrl.text.trim();

    final int idx = _myNotebookItems.indexWhere((e) => e.id == item.id);
    if (idx != -1) {
      setState(() {
        _myNotebookItems[idx] = MediaItem(
          id: item.id,
          title: updatedTitle,
          url: item.url,
          sourceName: item.sourceName,
          tags: updatedTags,
          isLocalFile: item.isLocalFile,
          isAudio: item.isAudio,
          isAnimated: item.isAnimated,
        );
      });
      await _saveCurrentAccountNotebook();
    }

    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('✅ 已更新梗圖名稱與標籤！'),
        duration: Duration(seconds: 1),
      ),
    );
  }

  Future<void> _deleteNotebookItem(MediaItem item) async {
    setState(() {
      _myNotebookItems.removeWhere((e) => e.id == item.id);
    });
    await _saveCurrentAccountNotebook();

    if (item.isLocalFile && item.url.contains('saved_notebook_media')) {
      try {
        final f = File(item.url);
        if (await f.exists()) await f.delete();
      } catch (_) {}
    } else if (item.url.contains(_supabaseBucket)) {
      await _deleteFromSupabase(item.url);
    }

    // 同步通知後端 ChromaDB 移除對應向量索引
    unawaited(() async {
      try {
        await http
            .post(
              Uri.parse('$_ragBaseUrl/api/memes/delete'),
              headers: {'Content-Type': 'application/json'},
              body: jsonEncode({
                'meme_id': item.id,
                'file_path': item.url,
                'public_url': item.url.startsWith('http') ? item.url : '',
              }),
            )
            .timeout(const Duration(seconds: 4));
        await _checkMemeRagHealth();
      } catch (_) {}
    }());

    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('🗑️ 已從雲端與小簿子徹底刪除！'),
        duration: Duration(seconds: 1),
      ),
    );
  }

  Future<void> _extractCloudMediaFromThreads(String rawUrl) async {
    try {
      final urlMatch = RegExp(r'https?://[^\s]+').firstMatch(rawUrl);
      final cleanUrl = (urlMatch?.group(0) ?? rawUrl)
          .replaceAll('threads.com', 'threads.net');

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('🔍 正在解析 Threads 貼文真實媒體（自動過濾假佔位長片）...')),
      );

      if (_isRagConnected) {
        try {
          final apiUri = Uri.parse('$_ragBaseUrl/api/threads/resolve')
              .replace(queryParameters: {'url': cleanUrl});
          final apiResp =
              await http.get(apiUri).timeout(const Duration(seconds: 8));
          if (apiResp.statusCode == 200) {
            final data = jsonDecode(utf8.decode(apiResp.bodyBytes));
            final mediaUrl = (data['media_url'] ?? '').toString();
            final isAnim = data['is_animated'] == true;
            if (mediaUrl.startsWith('http')) {
              await _saveCloudUrlToNotebook(
                mediaUrl,
                isAnim ? 'Threads 短片動圖' : 'Threads 貼文圖片',
                isAudio: false,
                isAnimated: isAnim,
              );
              return;
            }
          } else if (apiResp.statusCode == 400) {
            final errData = jsonDecode(utf8.decode(apiResp.bodyBytes));
            final detail = (errData['detail'] ?? '').toString();
            if (detail.contains('30 秒') || detail.contains('假佔位')) {
              throw Exception(detail);
            }
          }
        } catch (e) {
          if (e.toString().contains('30 秒') || e.toString().contains('假佔位')) {
            rethrow;
          }
          // 若後端暫時無回應則自動退回本機安全解析
        }
      }

      final resp = await http.get(Uri.parse(cleanUrl), headers: {
        'User-Agent':
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept-Language': 'zh-TW,zh;q=0.9',
      }).timeout(const Duration(seconds: 8));

      if (resp.statusCode != 200) throw Exception('無法讀取貼文 (${resp.statusCode})');
      final html = utf8.decode(resp.bodyBytes, allowMalformed: true);

      String? extractedVideoUrl;
      final ogVid = RegExp(
              r'property="og:video(?::secure_url)?"\s+content="([^"]+)"')
          .firstMatch(html);
      extractedVideoUrl = ogVid?.group(1)?.replaceAll('&amp;', '&');

      if (extractedVideoUrl != null && extractedVideoUrl.startsWith('http')) {
        bool isLikelyDummy = false;
        try {
          final head = await http
              .head(Uri.parse(extractedVideoUrl))
              .timeout(const Duration(seconds: 4));
          final len = int.tryParse(head.headers['content-length'] ?? '') ?? 0;
          if (len > 15 * 1024 * 1024) {
            isLikelyDummy = true;
          }
        } catch (_) {}
        if (!isLikelyDummy) {
          await _saveCloudUrlToNotebook(
            extractedVideoUrl,
            'Threads 動圖本體',
            isAudio: false,
            isAnimated: true,
          );
          return;
        }
      }

      final Set<String> validPostUrls = {};
      final imgRegex = RegExp(
          r'https:\\?/\\?/scontent[^"\s<>]+?\.(?:jpg|jpeg|png|webp)(?:[^"\s<>]*)');
      for (final m in imgRegex.allMatches(html)) {
        String candidate = (m.group(0) ?? '')
            .replaceAll(r'\/', '/')
            .replaceAll(r'\u0026', '&')
            .replaceAll('&amp;', '&');
        final lower = candidate.toLowerCase();
        if (lower.contains('static.cdninstagram.com') ||
            lower.contains('rsrc.php') ||
            lower.contains('t51.2885-19') ||
            lower.contains('150x150') ||
            lower.contains('s100x100') ||
            lower.contains('profile_pic')) {
          continue;
        }
        if (candidate.contains('t51.2885-15') || candidate.contains('e35')) {
          validPostUrls.add(candidate);
        }
      }

      if (validPostUrls.isEmpty) {
        final ogMatch =
            RegExp(r'property="og:image"\s+content="([^"]+)"').firstMatch(html);
        final ogUrl = ogMatch?.group(1)?.replaceAll('&amp;', '&');
        if (ogUrl != null &&
            ogUrl.startsWith('http') &&
            !ogUrl.contains('static.cdninstagram.com') &&
            !ogUrl.contains('rsrc.php') &&
            !ogUrl.contains('t51.2885-19') &&
            !ogUrl.contains('150x150')) {
          validPostUrls.add(ogUrl);
        }
      }

      if (validPostUrls.isEmpty) {
        throw Exception('未偵測到貼文正片或動圖（已自動過濾頭像與官方圖標）');
      }

      int added = 0;
      for (final imgUrl in validPostUrls.take(9)) {
        if (_myNotebookItems.any((e) => e.url == imgUrl)) continue;
        final isAnim = _detectAnimatedByUrl(imgUrl);
        final itemId = 'th_${DateTime.now().millisecondsSinceEpoch}_$added';
        _myNotebookItems.insert(
          0,
          MediaItem(
            id: itemId,
            title: 'Threads 串文圖_${added + 1}',
            url: imgUrl,
            sourceName: 'Threads 雲端',
            tags: const ['Threads'],
            isLocalFile: false,
            isAnimated: isAnim,
          ),
        );
        added++;
      }

      setState(() {});
      await _saveCurrentAccountNotebook();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('☁️ 已將 $added 張 Threads 圖片收錄至雲端小簿子！')),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('⚠️ Threads 解析提示：$e')));
    }
  }

  Future<Uint8List?> _readFormatBytes(
      ClipboardReader reader, SimpleFileFormat format) async {
    final completer = Completer<Uint8List?>();
    reader.getFile(format, (file) async {
      completer.complete(await file.readAll());
    });
    return completer.future;
  }

  Future<void> _toggleFavoriteInNotebook(MediaItem item) async {
    if (_currentUserAccount == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('⚠️ 請先登入帳號才能使用雲端小簿子！')),
      );
      _showLoginDialog();
      return;
    }

    final exists = _myNotebookItems.any((e) =>
        e.url == item.url || e.id == item.id || e.fullUrl == item.url);
    final bool isAnim = item.isAnimated || _detectAnimatedByUrl(item.url);
    final favQuery = _searchQuery.trim();
    final initialTags = <String>{
      ...item.tags.where((t) => t.trim().isNotEmpty && t.trim() != item.sourceName.trim()),
      if (favQuery.isNotEmpty) favQuery,
    }.toList();

    setState(() {
      if (exists) {
        _myNotebookItems.removeWhere((e) =>
            e.url == item.url || e.id == item.id || e.fullUrl == item.url);
      } else {
        _myNotebookItems.insert(
          0,
          MediaItem(
            id: item.id,
            title: item.title,
            url: item.url,
            fullUrl: item.url,
            sourceName: item.sourceName,
            tags: initialTags,
            isLocalFile: false,
            isAudio: item.isAudio,
            isAnimated: isAnim,
          ),
        );
      }
    });
    await _saveCurrentAccountNotebook();

    if (favQuery.isNotEmpty) {
      unawaited(_sendFavoriteTrainingFeedback(
        query: favQuery,
        item: item,
        isPositive: !exists,
      ));
    }

    if (!exists && !item.isAudio && !item.url.toLowerCase().contains('.mp4')) {
      unawaited(() async {
        try {
          Uint8List? bytes;
          String mime = isAnim ? 'image/gif' : 'image/png';
          String ext = isAnim ? 'gif' : 'png';

          final urlsToTry = <String>[
            if ((item.fullUrl ?? '').isNotEmpty) item.fullUrl!,
            item.url,
            _buildProxiedImageUrl(item.fullUrl ?? item.url),
            if ((item.thumbnailUrl ?? '').isNotEmpty)
              _buildProxiedImageUrl(item.thumbnailUrl!),
          ];
          for (final u in urlsToTry) {
            if (!u.startsWith('http')) continue;
            try {
              final resp = await http
                  .get(Uri.parse(u))
                  .timeout(const Duration(seconds: 10));
              if (resp.statusCode == 200 && resp.bodyBytes.isNotEmpty) {
                bytes = resp.bodyBytes;
                final ct = (resp.headers['content-type'] ?? '').toLowerCase();
                if (ct.contains('gif') || _isStandardGifBytes(bytes)) {
                  mime = 'image/gif';
                  ext = 'gif';
                } else if (ct.contains('webp')) {
                  mime = 'image/webp';
                  ext = 'webp';
                } else if (ct.contains('jpeg') || ct.contains('jpg')) {
                  mime = 'image/jpeg';
                  ext = 'jpg';
                } else {
                  mime = 'image/png';
                  ext = 'png';
                }
                break;
              }
            } catch (_) {}
          }

          if (bytes == null || bytes.isEmpty) return;

          // 直接上傳至 Supabase Storage，避免小簿子依賴不穩定的外部防盜連網址
          final safeId = item.id.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
          final fileName =
              '${_currentUserAccount}_${DateTime.now().millisecondsSinceEpoch}_$safeId.$ext';
          final supaUrl = await _uploadBytesToSupabase(bytes, fileName, mime);
          final finalUrl =
              (supaUrl != null && supaUrl.isNotEmpty) ? supaUrl : item.url;
          final bool finalAnim = isAnim || ext == 'gif' || ext == 'webp';

          if (mounted && supaUrl != null && supaUrl.isNotEmpty) {
            final idx = _myNotebookItems.indexWhere(
                (e) => e.id == item.id || e.url == item.url);
            if (idx != -1) {
              final old = _myNotebookItems[idx];
              setState(() {
                _myNotebookItems[idx] = MediaItem(
                  id: old.id,
                  title: old.title,
                  url: finalUrl,
                  fullUrl: item.url,
                  sourceName:
                      finalAnim ? 'Supabase 雲端動圖' : 'Supabase 雲端媒體',
                  tags: old.tags,
                  isLocalFile: false,
                  isAudio: old.isAudio,
                  isAnimated: finalAnim,
                );
              });
              await _saveCurrentAccountNotebook();
            }
          }

          final distillHint = <String>{
            if (favQuery.isNotEmpty) favQuery,
            if (item.title.trim().isNotEmpty) item.title.trim(),
            ...initialTags.where((e) => e.trim().isNotEmpty),
          }.join(' ');
          _enrichNotebookItemWithGeminiVision(item.id, bytes, mime);
          unawaited(_triggerReverseImageDistillInBackground(
            item.id,
            bytes,
            mime,
            distillHint,
            publicUrl: finalUrl,
          ));
        } catch (_) {}
      }());
    }

    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(exists
            ? '已從雲端小簿子移除'
            : (isAnim ? '🎞️ 已辨識為動圖並加入雲端小簿子！' : '☁️ 已加入雲端小簿子！')),
        duration: const Duration(seconds: 1),
      ),
    );
  }

  // =========================================================================
  // 4. 記憶體轉碼、單次開啟快取複用、跨視窗拖曳（LINE）與剪貼簿複製（其他軟體）
  // =========================================================================
  bool _isStandardGifBytes(Uint8List bytes) {
    return bytes.length >= 6 &&
        bytes[0] == 0x47 &&
        bytes[1] == 0x49 &&
        bytes[2] == 0x46 &&
        bytes[3] == 0x38;
  }

  Uint8List _transcodeAnimationToGifInMemory(Uint8List rawBytes) {
    if (_isStandardGifBytes(rawBytes)) {
      return rawBytes;
    }
    try {
      final decoded = img.decodeWebP(rawBytes) ?? img.decodeImage(rawBytes);
      if (decoded != null && decoded.numFrames > 1) {
        final gifEncoder = img.GifEncoder(repeat: 0);
        final int maxFrames = decoded.numFrames > 15 ? 15 : decoded.numFrames;
        for (int i = 0; i < maxFrames; i++) {
          gifEncoder.addFrame(decoded.getFrame(i), duration: 8);
        }
        final encoded = gifEncoder.finish();
        if (encoded != null && encoded.isNotEmpty) {
          return Uint8List.fromList(encoded);
        }
      }
    } catch (_) {}
    return rawBytes;
  }

  /// 準備實體中繼檔案（同張梗圖自動複用快取，並加上防盜連 Headers 避免超時）
  Future<File> _prepareRelayFileForDrag(MediaItem item) async {
    final relayDir = await _getRelayTempDir();
    final String safeKey = item.id.hashCode.abs().toString();
    final String cleanUrl =
        item.isLocalFile ? item.url : _unwrapMetaAndCleanUrl(item.url);

    String expectedExt = 'png';
    if (item.isAudio) {
      expectedExt = item.isLocalFile ? item.url.split('.').last : 'mp3';
    } else if (cleanUrl.toLowerCase().contains('.mp4')) {
      expectedExt = 'mp4';
    } else if (item.isAnimated || _detectAnimatedByUrl(cleanUrl)) {
      expectedExt = 'gif';
    }

    final File cachedFile = File('${relayDir.path}/relay_$safeKey.$expectedExt');
    if (await cachedFile.exists() && await cachedFile.length() > 0) {
      return cachedFile;
    }

    if (item.isLocalFile && await File(item.url).exists()) {
      final rawBytes = await File(item.url).readAsBytes();
      if (item.isAudio) {
        await cachedFile.writeAsBytes(rawBytes);
        return cachedFile;
      } else if (item.isAnimated) {
        final gifBytes = _transcodeAnimationToGifInMemory(rawBytes);
        final gifFile = File('${relayDir.path}/relay_$safeKey.gif');
        await gifFile.writeAsBytes(gifBytes);
        return gifFile;
      } else {
        Uint8List outBytes = rawBytes;
        final isPngHeader = rawBytes.length >= 4 &&
            rawBytes[0] == 0x89 &&
            rawBytes[1] == 0x50 &&
            rawBytes[2] == 0x4E &&
            rawBytes[3] == 0x47;
        if (!isPngHeader) {
          final decoded = img.decodeImage(rawBytes);
          if (decoded != null) {
            outBytes = Uint8List.fromList(img.encodePng(decoded));
          }
        }
        await cachedFile.writeAsBytes(outBytes);
        return cachedFile;
      }
    } else {
      final List<String> candidateUrls = [];
      final String primaryFull = item.fullUrl != null && item.fullUrl!.isNotEmpty
          ? _unwrapMetaAndCleanUrl(item.fullUrl!)
          : cleanUrl;
      if (primaryFull.startsWith('http')) candidateUrls.add(primaryFull);
      if (cleanUrl.startsWith('http') && !candidateUrls.contains(cleanUrl)) {
        candidateUrls.add(cleanUrl);
      }
      if (item.thumbnailUrl != null &&
          item.thumbnailUrl!.startsWith('http') &&
          !candidateUrls.contains(item.thumbnailUrl!)) {
        candidateUrls.add(item.thumbnailUrl!);
      }

      http.Response? response;
      for (final rawCandUrl in candidateUrls) {
        final candUrl = _normalizeBackendAssetUrl(rawCandUrl);
        try {
          final uri = Uri.parse(candUrl);
          final directResp = await http.get(
            uri,
            headers: {
              'User-Agent':
                  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
              'Accept':
                  'image/avif,image/webp,image/apng,image/gif,image/*,*/*;q=0.8',
              'Referer': '${uri.scheme}://${uri.host}/',
            },
          ).timeout(const Duration(seconds: 6));
          if (directResp.statusCode == 200 && directResp.bodyBytes.isNotEmpty) {
            response = directResp;
            break;
          }
        } catch (_) {}

        if (_isRagConnected) {
          try {
            final proxyUrl = item.isAudio
                ? '$_ragBaseUrl/api/audio/proxy?url=${Uri.encodeComponent(candUrl)}'
                : _buildProxiedImageUrl(candUrl);
            final proxiedResp = await http
                .get(Uri.parse(proxyUrl))
                .timeout(const Duration(seconds: 8));
            if (proxiedResp.statusCode == 200 &&
                proxiedResp.bodyBytes.isNotEmpty) {
              response = proxiedResp;
              break;
            }
          } catch (_) {}
        }
      }

      if (response == null || response.statusCode != 200) {
        throw Exception('圖床與縮圖備援皆無法下載 (${response?.statusCode ?? "timeout"})');
      }
      final rawBytes = response.bodyBytes;

      final bool isAnim = item.isAnimated ||
          _detectAnimatedByUrl(cleanUrl) ||
          _detectAnimatedByBytes(rawBytes);

      if (item.isAudio) {
        final audioFile = File('${relayDir.path}/relay_$safeKey.mp3');
        await audioFile.writeAsBytes(rawBytes);
        return audioFile;
      } else if (cleanUrl.toLowerCase().contains('.mp4')) {
        final mp4File = File('${relayDir.path}/relay_$safeKey.mp4');
        await mp4File.writeAsBytes(rawBytes);
        return mp4File;
      } else if (isAnim) {
        final gifBytes = _transcodeAnimationToGifInMemory(rawBytes);
        final gifFile = File('${relayDir.path}/relay_$safeKey.gif');
        await gifFile.writeAsBytes(gifBytes);
        return gifFile;
      } else {
        Uint8List outBytes = rawBytes;
        final isPngHeader = rawBytes.length >= 4 &&
            rawBytes[0] == 0x89 &&
            rawBytes[1] == 0x50 &&
            rawBytes[2] == 0x4E &&
            rawBytes[3] == 0x47;
        if (!isPngHeader) {
          final decoded = img.decodeImage(rawBytes);
          if (decoded != null) {
            outBytes = Uint8List.fromList(img.encodePng(decoded));
          }
        }
        await cachedFile.writeAsBytes(outBytes);
        return cachedFile;
      }
    }
  }

  /// 將卡片包裝成支援 Windows 原生跨視窗拖曳的元件（含超時保護，不崩潰）
  Widget _buildSystemDraggableCard({
    required MediaItem item,
    required Widget child,
  }) {
    return DragItemWidget(
      dragItemProvider: (request) async {
        try {
          if (_searchQuery.trim().isNotEmpty) {
            _sendMemeRagFeedback(item);
          }
          _autoIngestWebMemeInBackground(item);
          final targetFile = await _prepareRelayFileForDrag(item);
          final dragItem = DragItem(
            localData: item.id,
            suggestedName: targetFile.uri.pathSegments.last,
          );
          dragItem.add(Formats.fileUri(Uri.file(targetFile.path)));
          return dragItem;
        } catch (e) {
          if (mounted) {
            ScaffoldMessenger.of(context).showSnackBar(
              SnackBar(
                content: Text('⚠️ 該圖床連線逾時或拒絕下載，請換一張試試（$e）'),
                duration: const Duration(seconds: 3),
              ),
            );
          }
          return null;
        }
      },
      allowedOperations: () => [DropOperation.copy],
      child: DraggableWidget(
        child: child,
      ),
    );
  }

  /// 點擊卡片：直接將標準 .gif / .png 實體檔案指標寫入剪貼簿（供 Discord / IG / FB 按 Ctrl+V 直貼）
  Future<void> _copyRelayFileToClipboard(MediaItem item) async {
    if (_isProcessing) return;
    if (_searchQuery.trim().isNotEmpty) {
      _sendMemeRagFeedback(item);
    }
    _autoIngestWebMemeInBackground(item);
    setState(() => _isProcessing = true);
    try {
      final clipboard = SystemClipboard.instance;
      if (clipboard == null) throw Exception('此裝置不支援系統剪貼簿');

      final targetFile = await _prepareRelayFileForDrag(item);

      final writerItem = DataWriterItem();
      writerItem.add(Formats.fileUri(Uri.file(targetFile.path)));
      await _writeClipboardWithRetry(clipboard, writerItem);

      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            item.isAudio
                ? '✅ 已複製 MP3 音檔！請至 Discord 按 Ctrl+V 貼上（LINE / IG / Messenger 請改點青色 🎞️ 轉成有聲 MP4）'
                : '✅ 已複製【${targetFile.uri.pathSegments.last}】！去 Discord / IG / FB 按 Ctrl+V 即可（傳 LINE 請直接按住卡片拖過去）',
          ),
          behavior: SnackBarBehavior.floating,
          duration: const Duration(seconds: 3),
        ),
      );
      unawaited(_minimizeWindowAfterCopy());
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('⚠️ 處理失敗：$e')));
    } finally {
      if (mounted) setState(() => _isProcessing = false);
    }
  }

  Future<void> _copyAudioAsMp4ToClipboard(MediaItem audio) async {
    if (_isProcessing) return;
    if (!_isRagConnected) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('⚠️ 轉為有聲 MP4 需連線 MemeRAG 後端，請檢查右上角 ⚙️')),
      );
      return;
    }
    setState(() => _isProcessing = true);
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('⏳ 正在合成有聲 MP4 短片，請稍候...'),
          duration: Duration(seconds: 2),
        ),
      );
    }
    try {
      final clipboard = SystemClipboard.instance;
      if (clipboard == null) throw Exception('此裝置不支援系統剪貼簿');

      final payload = <String, dynamic>{
        'title': audio.title,
        'max_duration': 15,
      };
      if (audio.isLocalFile) {
        final localBytes = await File(audio.url).readAsBytes();
        payload['audio_base64'] = base64Encode(localBytes);
      } else {
        payload['audio_url'] = audio.url;
      }

      final resp = await http
          .post(
            Uri.parse('$_ragBaseUrl/api/sounds/to-mp4'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode(payload),
          )
          .timeout(const Duration(seconds: 20));
      if (resp.statusCode != 200 || resp.bodyBytes.isEmpty) {
        throw Exception('MP4 合成失敗 (${resp.statusCode})');
      }

      final tempRoot = await getTemporaryDirectory();
      final relayDir = Directory('${tempRoot.path}/meme_clipboard_relay');
      if (!await relayDir.exists()) {
        await relayDir.create(recursive: true);
      }
      final safeKey = audio.id.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
      final mp4File = File('${relayDir.path}/sound_$safeKey.mp4');
      await mp4File.writeAsBytes(resp.bodyBytes);

      final writerItem = DataWriterItem();
      writerItem.add(Formats.fileUri(Uri.file(mp4File.path)));
      await _writeClipboardWithRetry(clipboard, writerItem);

      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('✅ 已轉為有聲 MP4 短片！可直接貼到 LINE / IG / Messenger 播放'),
          behavior: SnackBarBehavior.floating,
          duration: Duration(seconds: 3),
        ),
      );
      unawaited(_minimizeWindowAfterCopy());
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('⚠️ 轉檔失敗：$e')));
    } finally {
      if (mounted) setState(() => _isProcessing = false);
    }
  }

  Future<void> _minimizeWindowAfterCopy() async {
    if (!_autoMinimizeAfterCopy || !Platform.isWindows) return;
    await Future.delayed(const Duration(milliseconds: 160));
    try {
      await _sniperChannel.invokeMethod('minimizeSelf');
    } catch (_) {}
  }

  // ignore: unused_element
  Future<void> _adaptiveCopyAndAutoPaste(
      MediaItem item, String processName) async {
    final procLower = processName.toLowerCase();
    final clipboard = SystemClipboard.instance;
    if (clipboard == null) return;

    try {
      final writerItem = DataWriterItem();
      final isPublicHttp = item.url.startsWith('http') &&
          !item.url.contains('127.0.0.1') &&
          !item.url.contains('/api/');

      if (procLower.contains('discord') && item.isAnimated && isPublicHttp) {
        writerItem.add(Formats.plainText(item.url));
      } else if (procLower.contains('line') && !item.isAnimated) {
        final targetFile = await _prepareRelayFileForDrag(item);
        final rawBytes = await targetFile.readAsBytes();
        final decoded = img.decodeImage(rawBytes);
        if (decoded != null) {
          final pngBytes = Uint8List.fromList(img.encodePng(decoded));
          writerItem.add(Formats.png(pngBytes));
        } else {
          writerItem.add(Formats.fileUri(Uri.file(targetFile.path)));
        }
      } else {
        final targetFile = await _prepareRelayFileForDrag(item);
        writerItem.add(Formats.fileUri(Uri.file(targetFile.path)));
      }

      await _writeClipboardWithRetry(clipboard, writerItem);
      if (Platform.isWindows) {
        await _sniperChannel
            .invokeMethod('pasteToTarget', {'minimizeSelf': true});
      }
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('自動貼上失敗：$e')));
    }
  }

  // ignore: unused_element
  Future<void> _showSniperQuickPickDialog(
      String initialOcr, String processName) async {
    if (_sniperDialogOpen || !mounted) return;
    _sniperDialogOpen = true;

    final ocrController = TextEditingController(
      text: initialOcr.replaceAll('\n', ' ').trim(),
    );
    String selectedStance = '';
    List<MediaItem> quickHits = [];
    bool loading = true;
    bool initialized = false;
    String searchError = '';

    Future<void> runQuickSearch(StateSetter setLocalState) async {
      final base = ocrController.text.trim();
      final q = selectedStance.isEmpty
          ? base
          : (base.isEmpty ? selectedStance : '$base $selectedStance');
      if (q.isEmpty) {
        setLocalState(() {
          quickHits = [];
          loading = false;
          searchError = '';
        });
        return;
      }
      setLocalState(() {
        loading = true;
        searchError = '';
      });
      try {
        final tempHits = <MediaItem>[];
        final tempIds = <String>{};
        final ok = await _fetchFromBackendWebSearch(
          query: q,
          type: 'all',
          aiRerank: _enableWebAiSearch,
          targetList: tempHits,
          loadedIds: tempIds,
          maxLimit: 4,
        );
        setLocalState(() {
          quickHits = tempHits.take(4).toList();
          loading = false;
          if (!ok && quickHits.isEmpty) {
            searchError = '後端尚未連線或搜尋逾時，請確認右上角 ⚙️ 伺服器網址';
          }
        });
      } catch (_) {
        setLocalState(() {
          loading = false;
          searchError = '連線失敗，請檢查 MemeRAG 伺服器狀態';
        });
      }
    }

    try {
      await showDialog<void>(
        context: context,
        builder: (ctx) {
          return StatefulBuilder(
            builder: (ctx, setLocalState) {
              if (!initialized) {
                initialized = true;
                Future.microtask(() => runQuickSearch(setLocalState));
              }
              final appLabel = processName.isEmpty
                  ? '目前視窗'
                  : processName.replaceAll('.exe', '');
              return AlertDialog(
                title: Row(
                  children: [
                    const Icon(Icons.bolt_rounded,
                        color: Colors.cyanAccent, size: 20),
                    const SizedBox(width: 6),
                    const Text('Alt+Q 讀心推薦', style: TextStyle(fontSize: 16)),
                    const Spacer(),
                    Chip(
                      label: Text('目標：$appLabel',
                          style: const TextStyle(fontSize: 11)),
                      visualDensity: VisualDensity.compact,
                    ),
                  ],
                ),
                content: SizedBox(
                  width: 500,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      TextField(
                        controller: ocrController,
                        maxLines: 1,
                        textInputAction: TextInputAction.search,
                        style: const TextStyle(fontSize: 13),
                        decoration: InputDecoration(
                          labelText: '偵測到的聊天室文字（可微調後按 Enter 重搜）',
                          border: const OutlineInputBorder(),
                          isDense: true,
                          suffixIcon: IconButton(
                            icon: const Icon(Icons.search, size: 18),
                            onPressed: () => runQuickSearch(setLocalState),
                          ),
                        ),
                        onSubmitted: (_) => runQuickSearch(setLocalState),
                      ),
                      const SizedBox(height: 8),
                      Wrap(
                        spacing: 6,
                        children: [
                          for (final stance in [
                            ('', '原句直搜'),
                            ('反諷 嗆回去', '嗆回去'),
                            ('敷衍 哈哈', '敷衍'),
                            ('安慰 拍拍', '安慰'),
                          ])
                            ChoiceChip(
                              label: Text(stance.$2,
                                  style: const TextStyle(fontSize: 12)),
                              selected: selectedStance == stance.$1,
                              visualDensity: VisualDensity.compact,
                              onSelected: (_) {
                                selectedStance = stance.$1;
                                runQuickSearch(setLocalState);
                              },
                            ),
                        ],
                      ),
                      const SizedBox(height: 12),
                      if (loading)
                        const SizedBox(
                          height: 220,
                          child: Center(child: CircularProgressIndicator()),
                        )
                      else if (searchError.isNotEmpty)
                        SizedBox(
                          height: 140,
                          child: Center(
                            child: Text(
                              searchError,
                              style: const TextStyle(color: Colors.orangeAccent),
                              textAlign: TextAlign.center,
                            ),
                          ),
                        )
                      else if (quickHits.isEmpty)
                        SizedBox(
                          height: 140,
                          child: Center(
                            child: Text(
                              ocrController.text.trim().isEmpty
                                  ? '未偵測到對話文字，請上方輸入關鍵字或選擇情緒立場'
                                  : '找不到符合「${ocrController.text.trim()}」的梗圖，請試著縮短關鍵字或切換立場',
                              textAlign: TextAlign.center,
                            ),
                          ),
                        )
                      else
                        SizedBox(
                          height: 280,
                          child: GridView.builder(
                            gridDelegate:
                                const SliverGridDelegateWithFixedCrossAxisCount(
                              crossAxisCount: 2,
                              crossAxisSpacing: 8,
                              mainAxisSpacing: 8,
                              childAspectRatio: 1.35,
                            ),
                            itemCount: quickHits.length,
                            itemBuilder: (_, idx) {
                              final item = quickHits[idx];
                              final rawThumb = item.thumbnailUrl ?? item.url;
                              final imgSrc = rawThumb.startsWith('/')
                                  ? '$_ragBaseUrl$rawThumb'
                                  : (_isRagConnected &&
                                          rawThumb.startsWith('http')
                                      ? _buildProxiedImageUrl(rawThumb)
                                      : rawThumb);
                              return InkWell(
                                borderRadius: BorderRadius.circular(8),
                                onTap: () async {
                                  Navigator.of(ctx).pop();
                                  await _adaptiveCopyAndAutoPaste(
                                      item, processName);
                                },
                                child: Container(
                                  decoration: BoxDecoration(
                                    borderRadius: BorderRadius.circular(8),
                                    border: Border.all(
                                        color: Colors.cyanAccent
                                            .withValues(alpha: 0.4)),
                                  ),
                                  clipBehavior: Clip.antiAlias,
                                  child: Stack(
                                    fit: StackFit.expand,
                                    children: [
                                      Image.network(
                                        imgSrc,
                                        fit: BoxFit.cover,
                                        cacheWidth: 320,
                                        errorBuilder: (_, __, ___) =>
                                            const Center(
                                                child: Icon(Icons.broken_image)),
                                      ),
                                      if (item.isAnimated)
                                        Positioned(
                                          top: 6,
                                          left: 6,
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(
                                                horizontal: 5, vertical: 2),
                                            decoration: BoxDecoration(
                                              color: Colors.black87,
                                              borderRadius:
                                                  BorderRadius.circular(4),
                                            ),
                                            child: const Text(
                                              'GIF',
                                              style: TextStyle(
                                                  fontSize: 10,
                                                  fontWeight: FontWeight.bold,
                                                  color: Colors.cyanAccent),
                                            ),
                                          ),
                                        ),
                                      Positioned(
                                        left: 0,
                                        right: 0,
                                        bottom: 0,
                                        child: Container(
                                          color: Colors.black54,
                                          padding: const EdgeInsets.symmetric(
                                              horizontal: 6, vertical: 3),
                                          child: Text(
                                            item.title,
                                            maxLines: 1,
                                            overflow: TextOverflow.ellipsis,
                                            style: const TextStyle(
                                                fontSize: 11,
                                                color: Colors.white),
                                          ),
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              );
                            },
                          ),
                        ),
                    ],
                  ),
                ),
                actions: [
                  TextButton(
                    onPressed: () => Navigator.of(ctx).pop(),
                    child: const Text('取消'),
                  ),
                ],
              );
            },
          );
        },
      );
    } finally {
      _sniperDialogOpen = false;
      ocrController.dispose();
    }
  }

  // ignore: unused_element
  Future<void> _showVideoToGifDialog() async {
    if (!_isRagConnected) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('⚠️ MemeRAG 尚未連線，請先點右上角 ⚙️ 確認後端網址'),
          ),
        );
      }
      return;
    }
    final urlCtrl = TextEditingController();
    bool running = false;
    String statusMsg = '';

    await showDialog<void>(
      context: context,
      builder: (ctx) {
        return StatefulBuilder(
          builder: (ctx, setLocalState) {
            Future<void> startSlicing() async {
              final u = urlCtrl.text.trim();
              if (u.isEmpty || running) return;
              setLocalState(() {
                running = true;
                statusMsg = '';
              });
              try {
                final resp = await http
                    .post(
                      Uri.parse('$_ragBaseUrl/api/distill-video-gif'),
                      headers: {'Content-Type': 'application/json'},
                      body: jsonEncode({
                        'video_url': u,
                        'max_clips': 4,
                        'clip_duration': 2.0,
                      }),
                    )
                    .timeout(const Duration(seconds: 90));
                if (resp.statusCode == 200) {
                  final data = jsonDecode(resp.body) as Map<String, dynamic>;
                  final count = data['clips_count'] ?? 0;
                  final title = data['video_title'] ?? '';
                  setLocalState(() {
                    running = false;
                    statusMsg = '✅ 已從《$title》切出 $count 張字幕循環 GIF 並寫入知識庫！';
                  });
                } else {
                  setLocalState(() {
                    running = false;
                    statusMsg = '❌ 失敗 (${resp.statusCode})：${resp.body}';
                  });
                }
              } catch (e) {
                setLocalState(() {
                  running = false;
                  statusMsg = '❌ 錯誤：$e';
                });
              }
            }

            return AlertDialog(
              title: const Row(
                children: [
                  Icon(Icons.movie_creation_outlined,
                      color: Colors.pinkAccent, size: 20),
                  SizedBox(width: 8),
                  Text('短影音一鍵切 GIF 動圖庫', style: TextStyle(fontSize: 16)),
                ],
              ),
              content: SizedBox(
                width: 440,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    TextField(
                      controller: urlCtrl,
                      textInputAction: TextInputAction.done,
                      onSubmitted: (_) => startSlicing(),
                      decoration: const InputDecoration(
                        labelText: '貼上 YouTube / Shorts / B站影片網址（按 Enter 開始）',
                        hintText: 'https://www.youtube.com/shorts/...',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                    ),
                    const SizedBox(height: 10),
                    if (running)
                      const Row(
                        children: [
                          SizedBox(
                              width: 18,
                              height: 18,
                              child: CircularProgressIndicator(strokeWidth: 2)),
                          SizedBox(width: 10),
                          Expanded(
                              child: Text('後端正在下載、依字幕切片並燒錄字幕入庫（約 15～45 秒）...',
                                  style: TextStyle(fontSize: 12))),
                        ],
                      )
                    else if (statusMsg.isNotEmpty)
                      Text(statusMsg, style: const TextStyle(fontSize: 12)),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: running ? null : () => Navigator.of(ctx).pop(),
                  child: const Text('關閉'),
                ),
                ElevatedButton.icon(
                  icon: const Icon(Icons.auto_awesome, size: 16),
                  label: const Text('開始切片並入庫'),
                  onPressed: running ? null : startSlicing,
                ),
              ],
            );
          },
        );
      },
    );
    urlCtrl.dispose();
  }

  // ignore: unused_element
  Future<void> _triggerTrendingCrawl() async {
    if (!_isRagConnected) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('⚠️ MemeRAG 尚未連線，請先點右上角 ⚙️ 確認後端網址'),
          ),
        );
      }
      return;
    }
    try {
      final resp = await http
          .post(
            Uri.parse('$_ragBaseUrl/api/admin/crawl-trending'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'limit': 12}),
          )
          .timeout(const Duration(seconds: 10));
      if (!mounted) return;
      if (resp.statusCode == 202 || resp.statusCode == 200) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('🔥 已啟動 PTT / 巴哈姆特熱梗雷達，新梗正在背景自動解析入庫！'),
          ),
        );
      } else {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('熱梗巡檢回傳 ${resp.statusCode}')),
        );
      }
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text('無法觸發熱梗巡檢：$e')));
    }
  }

  Future<void> _safeToggleAudio(MediaItem item) async {
    if (_searchQuery.trim().isNotEmpty) {
      _sendMemeRagFeedback(item);
    }
    try {
      if (_playingAudioId == item.id) {
        await _audioPlayer.stop();
        setState(() => _playingAudioId = null);
        return;
      }
      await _audioPlayer.stop();
      setState(() => _playingAudioId = item.id);

      if (item.isLocalFile && await File(item.url).exists()) {
        await _audioPlayer.play(DeviceFileSource(item.url));
      } else if (_isRagConnected && item.url.startsWith('http')) {
        final proxiedUrl =
            '$_ragBaseUrl/api/audio/proxy?url=${Uri.encodeComponent(item.url)}';
        await _audioPlayer.play(UrlSource(proxiedUrl));
      } else {
        final headResp = await http
            .head(Uri.parse(item.url))
            .timeout(const Duration(seconds: 5));
        final contentType = headResp.headers['content-type'] ?? '';
        if (headResp.statusCode != 200 ||
            (!contentType.contains('audio') &&
                !contentType.contains('octet-stream'))) {
          throw Exception('無效音訊');
        }
        await _audioPlayer.play(UrlSource(item.url));
      }

      _audioPlayer.onPlayerComplete.listen((_) {
        if (mounted) setState(() => _playingAudioId = null);
      });
    } catch (_) {
      if (!mounted) return;
      setState(() => _playingAudioId = null);
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('⚠️ 此音效來源暫時無法連線，已自動略過')),
      );
    }
  }

  bool _isTextInputFocused() {
    final focusCtx = FocusManager.instance.primaryFocus?.context;
    if (focusCtx == null) return false;
    if (focusCtx.widget is EditableText || focusCtx.widget is TextField) {
      return true;
    }
    bool insideTextField = false;
    focusCtx.visitAncestorElements((element) {
      if (element.widget is EditableText || element.widget is TextField) {
        insideTextField = true;
        return false;
      }
      return true;
    });
    return insideTextField;
  }

  @override
  Widget build(BuildContext context) {
    final bool isCompact = MediaQuery.of(context).size.width < 600;
    final List<String> activeCategories =
        _currentTabIndex == 2 ? _audioCategories : const [];

    final String activeSelected = _selectedAudioCategory;

    return Focus(
      autofocus: true,
      onKeyEvent: (node, event) {
        if (event is KeyDownEvent &&
            event.logicalKey == LogicalKeyboardKey.keyV &&
            HardwareKeyboard.instance.isControlPressed) {
          if (_isTextInputFocused()) {
            return KeyEventResult.ignored;
          }
          _pasteFromClipboardToNotebook();
          return KeyEventResult.handled;
        }
        return KeyEventResult.ignored;
      },
      child: Scaffold(
          appBar: AppBar(
            titleSpacing: isCompact ? 8 : 16,
            title: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Flexible(
                  child: Text(
                    isCompact ? '⚡ 動圖剪貼簿' : '⚡ 全格式動圖中繼剪貼簿',
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(fontSize: isCompact ? 13 : 17),
                  ),
                ),
                SizedBox(width: isCompact ? 6 : 10),
                Tooltip(
                  message: _isRagConnected
                      ? 'MemeRAG 向量引擎已連線（$_ragBaseUrl・索引 $_ragMemeCount 筆${_isRagFinetuned ? "・已載入微調模型" : ""}），點擊重新檢查'
                      : (_isRagWarmingUp
                          ? '正在啟動本地 MemeRAG 向量引擎（載入模型中，請稍候）...'
                          : '尚未偵測到 $_ragBaseUrl 後端服務，點擊重試連線'),
                  child: InkWell(
                    onTap: _showHealthDiagnosticsDialog,
                    borderRadius: BorderRadius.circular(16),
                    child: Container(
                      padding: EdgeInsets.symmetric(
                          horizontal: isCompact ? 6 : 9,
                          vertical: isCompact ? 3 : 4),
                      decoration: BoxDecoration(
                        color: _isRagConnected
                            ? Colors.green.withValues(alpha: 0.18)
                            : (_isRagWarmingUp
                                ? Colors.amber.withValues(alpha: 0.18)
                                : Colors.grey.withValues(alpha: 0.18)),
                        borderRadius: BorderRadius.circular(16),
                        border: Border.all(
                          color: _isRagConnected
                              ? Colors.greenAccent.withValues(alpha: 0.7)
                              : (_isRagWarmingUp
                                  ? Colors.amberAccent.withValues(alpha: 0.7)
                                  : Colors.grey.withValues(alpha: 0.5)),
                        ),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Container(
                            width: 7,
                            height: 7,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              color: _isRagConnected
                                  ? Colors.greenAccent
                                  : (_isRagWarmingUp
                                      ? Colors.amberAccent
                                      : Colors.grey),
                              boxShadow: _isRagConnected
                                  ? [
                                      BoxShadow(
                                        color: Colors.greenAccent
                                            .withValues(alpha: 0.7),
                                        blurRadius: 6,
                                      )
                                    ]
                                  : null,
                            ),
                          ),
                          const SizedBox(width: 4),
                          Text(
                            _isRagConnected
                                ? (isCompact ? '已連線' : 'MemeRAG 向量引擎已連線')
                                : (_isRagWarmingUp
                                    ? (isCompact ? '啟動中...' : 'MemeRAG 啟動中...')
                                    : (isCompact ? '離線' : 'MemeRAG 離線')),
                            style: TextStyle(
                              fontSize: isCompact ? 10 : 11,
                              fontWeight: FontWeight.w600,
                              color: _isRagConnected
                                  ? Colors.greenAccent
                                  : (_isRagWarmingUp
                                      ? Colors.amberAccent
                                      : Colors.grey.shade400),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
            actions: isCompact
                ? [
                    IconButton(
                      icon: const Icon(Icons.psychology_alt,
                          size: 19, color: Colors.cyanAccent),
                      tooltip: '🧠 餵食梗知識網址',
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 32, minHeight: 32),
                      onPressed: _showIngestKnowledgeUrlDialog,
                    ),
                    IconButton(
                      icon: const Icon(Icons.content_paste_go, size: 19),
                      tooltip: '萬能貼上收錄 (Ctrl+V)',
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 32, minHeight: 32),
                      onPressed: _pasteFromClipboardToNotebook,
                    ),
                    IconButton(
                      icon: Icon(
                        _currentUserAccount != null
                            ? Icons.verified_user
                            : Icons.person_outline,
                        size: 19,
                        color: _currentUserAccount != null
                            ? Colors.greenAccent
                            : Colors.orange,
                      ),
                      tooltip: _currentUserAccount ?? '帳號密碼登入',
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 32, minHeight: 32),
                      onPressed: _showLoginDialog,
                    ),
                    IconButton(
                      icon: const Icon(Icons.refresh, size: 19),
                      tooltip: '重新抓取',
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 32, minHeight: 32),
                      onPressed: _triggerKeywordFetch,
                    ),
                    IconButton(
                      icon: const Icon(Icons.cleaning_services_rounded,
                          size: 19, color: Colors.amberAccent),
                      tooltip: '一鍵清空暫存動圖',
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 32, minHeight: 32),
                      onPressed: () => _clearTempRelayFolder(silent: false),
                    ),
                    IconButton(
                      icon: const Icon(Icons.settings, size: 19),
                      tooltip: 'API Key 設定 (Gemini / GIPHY)',
                      padding: EdgeInsets.zero,
                      constraints:
                          const BoxConstraints(minWidth: 32, minHeight: 32),
                      onPressed: _showApiKeySettingsDialog,
                    ),
                  ]
                : [
                    OutlinedButton.icon(
                      onPressed: _showIngestKnowledgeUrlDialog,
                      icon: const Icon(Icons.psychology_alt,
                          size: 18, color: Colors.cyanAccent),
                      label: const Text('🧠 餵食梗知識網址',
                          style: TextStyle(fontSize: 12)),
                    ),
                    const SizedBox(width: 6),
                    FilledButton.tonalIcon(
                      onPressed: _pasteFromClipboardToNotebook,
                      icon: const Icon(Icons.content_paste_go, size: 18),
                      label: const Text('萬能貼上收錄 (Ctrl+V)',
                          style: TextStyle(fontSize: 12)),
                    ),
                    const SizedBox(width: 6),
                    TextButton.icon(
                      onPressed: _showLoginDialog,
                      icon: Icon(
                        _currentUserAccount != null
                            ? Icons.verified_user
                            : Icons.person_outline,
                        color: _currentUserAccount != null
                            ? Colors.greenAccent
                            : Colors.orange,
                      ),
                      label: Text(
                        _currentUserAccount ?? '帳號密碼登入',
                        style: const TextStyle(fontSize: 12),
                      ),
                    ),
                    IconButton(
                      icon: const Icon(Icons.refresh),
                      tooltip: '重新抓取',
                      onPressed: _triggerKeywordFetch,
                    ),
                    IconButton(
                      icon: const Icon(Icons.cleaning_services_rounded,
                          color: Colors.amberAccent),
                      tooltip: '一鍵清空暫存動圖',
                      onPressed: () => _clearTempRelayFolder(silent: false),
                    ),
                    IconButton(
                      icon: const Icon(Icons.settings),
                      tooltip: 'API Key 設定 (Gemini / GIPHY)',
                      onPressed: _showApiKeySettingsDialog,
                    ),
                  ],
            bottom: TabBar(
              controller: _tabController,
              isScrollable: true,
              tabs: [
                const Tab(icon: Icon(Icons.image), text: '全部'),
                const Tab(icon: Icon(Icons.animation), text: '真動圖 (GIF)'),
                const Tab(icon: Icon(Icons.graphic_eq), text: '迷因語音'),
                Tab(
                  icon: const Icon(Icons.cloud_done),
                  text: _currentUserAccount == null
                      ? '雲端小簿子 (已鎖定)'
                      : '雲端小簿子 (${_myNotebookItems.length})',
                ),
              ],
            ),
          ),
          body: Column(
            children: [
              Padding(
                padding: EdgeInsets.fromLTRB(
                    isCompact ? 8 : 12, isCompact ? 8 : 12, isCompact ? 8 : 12, 4),
                child: Row(
                  children: [
                    Expanded(
                      child: TextField(
                        controller: _searchController,
                        focusNode: _searchFocusNode,
                        style: TextStyle(fontSize: isCompact ? 13 : 14),
                        textInputAction: TextInputAction.search,
                        onSubmitted: (_) => _triggerKeywordFetch(),
                        onChanged: (val) {
                          setState(() {
                            _searchQuery = val;
                            if (val.trim().isEmpty) {
                              _aiSearchResults = [];
                              _aiExpandedHint = '';
                            }
                          });
                        },
                        decoration: InputDecoration(
                          isDense: isCompact,
                          contentPadding: isCompact
                              ? const EdgeInsets.symmetric(
                                  horizontal: 10, vertical: 8)
                              : null,
                          hintText: _currentTabIndex == 3
                              ? (isCompact ? '角色/情境 AI 搜圖...' : '輸入角色名稱、情境描述或 #標籤（按 Enter 啟動 AI 語意搜圖）...')
                              : (isCompact ? '輸入關鍵詞按 Enter...' : '輸入關鍵詞按 Enter 搜圖...'),
                          prefixIcon: IconButton(
                            icon: Icon(Icons.search, size: isCompact ? 18 : 22),
                            onPressed: _triggerKeywordFetch,
                          ),
                          suffixIcon: _searchQuery.isNotEmpty
                              ? IconButton(
                                  icon: Icon(Icons.clear,
                                      size: isCompact ? 18 : 22),
                                  onPressed: () {
                                    _searchController.clear();
                                    setState(() {
                                      _searchQuery = '';
                                      _aiSearchResults = [];
                                      _aiExpandedHint = '';
                                      _webAiStatusHint = '';
                                      _webAiMatchReasons.clear();
                                    });
                                    _triggerKeywordFetch();
                                  },
                                )
                              : null,
                          border: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(12),
                          ),
                          filled: true,
                        ),
                      ),
                    ),
                    if (_currentTabIndex == 0 || _currentTabIndex == 1) ...[
                      SizedBox(width: isCompact ? 6 : 8),
                      Tooltip(
                        message: '✨ AI 情境搜圖（語意擴展＋視覺網格重排）',
                        child: FilterChip(
                          visualDensity: isCompact
                              ? VisualDensity.compact
                              : VisualDensity.standard,
                          padding: isCompact
                              ? const EdgeInsets.symmetric(horizontal: 4)
                              : null,
                          avatar: Icon(Icons.auto_awesome,
                              size: isCompact ? 14 : 16),
                          label: Text(
                            isCompact ? 'AI' : '✨ AI 情境搜圖',
                            style: TextStyle(fontSize: isCompact ? 11 : 12),
                          ),
                          selected: _enableWebAiSearch,
                          onSelected: (val) {
                            setState(() => _enableWebAiSearch = val);
                            if (_searchQuery.trim().isNotEmpty) {
                              _triggerKeywordFetch();
                            }
                          },
                        ),
                      ),
                      const SizedBox(width: 6),
                      Tooltip(
                        message: _preferPrivateLibrary
                            ? '經典梗圖優先 (點擊切換網路圖優先)'
                            : '網路圖優先 (點擊切換經典梗圖優先)',
                        child: ActionChip(
                          visualDensity: isCompact
                              ? VisualDensity.compact
                              : VisualDensity.standard,
                          padding: isCompact
                              ? const EdgeInsets.symmetric(horizontal: 4)
                              : null,
                          avatar: Icon(
                            _preferPrivateLibrary
                                ? Icons.collections_bookmark_rounded
                                : Icons.public_rounded,
                            size: isCompact ? 14 : 16,
                            color: _preferPrivateLibrary
                                ? Colors.amberAccent
                                : Colors.cyanAccent,
                          ),
                          label: Text(
                            _preferPrivateLibrary
                                ? (isCompact ? '經典梗圖' : '經典梗圖優先')
                                : (isCompact ? '網路圖' : '網路圖優先'),
                            style: TextStyle(fontSize: isCompact ? 11 : 12),
                          ),
                          onPressed: () {
                            setState(() =>
                                _preferPrivateLibrary = !_preferPrivateLibrary);
                            if (_searchQuery.trim().isNotEmpty) {
                              _triggerKeywordFetch();
                            }
                          },
                        ),
                      ),
                    ],
                  ],
                ),
              ),
              if (activeCategories.isNotEmpty)
                SizedBox(
                  height: 44,
                  child: ListView.separated(
                    padding: const EdgeInsets.symmetric(horizontal: 12),
                    scrollDirection: Axis.horizontal,
                    itemCount: activeCategories.length,
                    separatorBuilder: (_, __) => const SizedBox(width: 8),
                    itemBuilder: (context, index) {
                      final cat = activeCategories[index];
                      final isSelected =
                          _searchQuery.trim().isEmpty && activeSelected == cat;
                      return ChoiceChip(
                        label: Text(cat),
                        selected: isSelected,
                        onSelected: (_) {
                          setState(() {
                            _searchController.clear();
                            _searchQuery = '';
                            _aiSearchResults = [];
                            _aiExpandedHint = '';
                            _webAiStatusHint = '';
                            _webAiMatchReasons.clear();
                            if (_currentTabIndex == 2) {
                              _selectedAudioCategory = cat;
                            }
                          });
                          _triggerKeywordFetch();
                        },
                      );
                    },
                  ),
                ),
              const SizedBox(height: 6),
              Expanded(
                child: TabBarView(
                  controller: _tabController,
                  children: [
                    _buildGridTab(
                      items: _memes,
                      scrollController: _memeScrollController,
                      isLoading: _isMemeLoading,
                      isLoadingMore: _isMemeLoadingMore,
                      onRefresh: () => _fetchMemesByKeyword(isRefresh: true),
                    ),
                    _buildGridTab(
                      items: _gifs,
                      scrollController: _gifScrollController,
                      isLoading: _isGifLoading,
                      isLoadingMore: _isGifLoadingMore,
                      onRefresh: () =>
                          _fetchAnimationsByKeyword(isRefresh: true),
                    ),
                    _buildAudioTab(),
                    _buildMyNotebookTab(),
                  ],
                ),
              ),
            ],
          ),
        ),
    );
  }

  Widget _buildGridTab({
    required List<MediaItem> items,
    required ScrollController scrollController,
    required bool isLoading,
    required bool isLoadingMore,
    required Future<void> Function() onRefresh,
  }) {
    if (isLoading) {
      return const Center(child: CircularProgressIndicator());
    }

    if (items.isEmpty) {
      if (_searchQuery.trim().isEmpty) {
        return const Center(
          child: Padding(
            padding: EdgeInsets.all(24),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Icon(Icons.search_rounded, size: 42, color: Colors.white38),
                SizedBox(height: 10),
                Text(
                  '請在上方輸入關鍵字並按 Enter 搜尋梗圖或動圖',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Colors.white70, fontSize: 13),
                ),
              ],
            ),
          ),
        );
      }
      return Column(
        children: [
          _buildSearchMissStickyBar(items),
          Expanded(
            child: Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Text('沒有找到符合的圖片，請換個關鍵詞試試'),
                  const SizedBox(height: 12),
                  FilledButton.tonal(
                    onPressed: onRefresh,
                    child: const Text('重新抓取'),
                  ),
                ],
              ),
            ),
          ),
        ],
      );
    }

    return RefreshIndicator(
      onRefresh: onRefresh,
      child: Column(
        children: [
          if (_searchQuery.trim().isNotEmpty) _buildSearchMissStickyBar(items),
          if (_webAiStatusHint.isNotEmpty && _searchQuery.trim().isNotEmpty)
            Container(
              width: double.infinity,
              margin: const EdgeInsets.fromLTRB(12, 6, 12, 2),
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              decoration: BoxDecoration(
                color: Colors.cyan.withValues(alpha: 0.14),
                borderRadius: BorderRadius.circular(10),
                border:
                    Border.all(color: Colors.cyanAccent.withValues(alpha: 0.45)),
              ),
              child: Text(
                '🧠 $_webAiStatusHint（已由 Gemini 視覺網格重排）',
                style: const TextStyle(fontSize: 12, color: Colors.cyanAccent),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          Expanded(
            child: CustomScrollView(
              controller: scrollController,
              slivers: [
                SliverPadding(
                  padding: const EdgeInsets.all(10),
                  sliver: SliverGrid(
                    gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                      crossAxisCount:
                          MediaQuery.of(context).size.width < 600 ? 2 : 3,
                      crossAxisSpacing: 8,
                      mainAxisSpacing: 8,
                      childAspectRatio: 0.78,
                    ),
                    delegate: SliverChildBuilderDelegate(
                      (context, index) {
                        final item = items[index];
                        final isSaved = _myNotebookItems.any((e) =>
                            e.url == item.url ||
                            e.id == item.id ||
                            e.fullUrl == item.url);

                        return _buildSystemDraggableCard(
                          item: item,
                          child: InkWell(
                            onTap: () => _copyRelayFileToClipboard(item),
                            borderRadius: BorderRadius.circular(12),
                            child: Card(
                              clipBehavior: Clip.antiAlias,
                              color: Colors.grey.shade900,
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.stretch,
                                children: [
                                  Expanded(
                                    child: Container(
                                      color: Colors.black54,
                                      padding: const EdgeInsets.all(4),
                                      child: Stack(
                                        fit: StackFit.expand,
                                        children: [
                                          _HoverPlayMemeImage(
                                            imageUrl: _buildProxiedImageUrl(
                                                item.fullUrl ?? item.url),
                                            staticUrl: _buildProxiedImageUrl(
                                              item.thumbnailUrl ?? item.url,
                                              staticFrame: !(item
                                                          .thumbnailUrl ??
                                                      item.url)
                                                  .contains(
                                                      'encrypted-tbn0.gstatic.com'),
                                            ),
                                            isAnimated: item.isAnimated,
                                            isLocalFile: false,
                                            onBroken: () {
                                              WidgetsBinding.instance
                                                  .addPostFrameCallback((_) {
                                                if (mounted &&
                                                    !_brokenUrls
                                                        .contains(item.url)) {
                                                  setState(() {
                                                    _brokenUrls.add(item.url);
                                                    items.removeWhere((e) =>
                                                        e.url == item.url);
                                                  });
                                                }
                                              });
                                            },
                                          ),
                                          if (item.isAnimated)
                                            Positioned(
                                              top: 2,
                                              left: 2,
                                              child: Container(
                                                padding:
                                                    const EdgeInsets.symmetric(
                                                        horizontal: 5,
                                                        vertical: 2),
                                                decoration: BoxDecoration(
                                                  color: Colors.black87,
                                                  borderRadius:
                                                      BorderRadius.circular(4),
                                                ),
                                                child: const Text(
                                                  '🎞️ 動圖',
                                                  style: TextStyle(
                                                      fontSize: 9,
                                                      color: Colors.cyanAccent,
                                                      fontWeight:
                                                          FontWeight.bold),
                                                ),
                                              ),
                                            ),
                                          Positioned(
                                            top: 2,
                                            right: 2,
                                            child: Row(
                                              mainAxisSize: MainAxisSize.min,
                                              children: [
                                                InkWell(
                                                  onTap: () =>
                                                      _copyRelayFileToClipboard(
                                                          item),
                                                  child: const CircleAvatar(
                                                    radius: 13,
                                                    backgroundColor:
                                                        Colors.black87,
                                                    child: Icon(
                                                      Icons.copy_rounded,
                                                      size: 14,
                                                      color: Colors.cyanAccent,
                                                    ),
                                                  ),
                                                ),
                                                const SizedBox(width: 4),
                                                InkWell(
                                                  onTap: () =>
                                                      _toggleFavoriteInNotebook(
                                                          item),
                                                  child: CircleAvatar(
                                                    radius: 13,
                                                    backgroundColor:
                                                        Colors.black87,
                                                    child: Icon(
                                                      isSaved
                                                          ? Icons.favorite
                                                          : Icons
                                                              .favorite_border,
                                                      size: 15,
                                                      color: isSaved
                                                          ? Colors.redAccent
                                                          : Colors.white70,
                                                    ),
                                                  ),
                                                ),
                                              ],
                                            ),
                                          ),
                                        ],
                                      ),
                                    ),
                                  ),
                                  Padding(
                                    padding: const EdgeInsets.all(8.0),
                                    child: Text(
                                      item.title,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                        fontWeight: FontWeight.bold,
                                        fontSize: 12,
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        );
                      },
                      childCount: identical(items, _gifs) &&
                              items.length > _maxGifDisplayCount
                          ? _maxGifDisplayCount
                          : (items.length > 24 ? 24 : items.length),
                    ),
                  ),
                ),
              ],
            ),
          ),
          if (isLoadingMore)
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 8),
              child: CircularProgressIndicator(strokeWidth: 2),
            ),
        ],
      ),
    );
  }

  Widget _buildMyNotebookTab() {
    if (_currentUserAccount == null) {
      return Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(Icons.cloud_outlined, size: 56, color: Colors.orange),
            const SizedBox(height: 12),
            const Text(
              '「萬能雲端小簿子」全格式動圖抽取、AI 情境與多標籤分類',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 6),
            const Text(
              '請先登入你的帳號（首次使用可點註冊建立專屬密碼）',
              style: TextStyle(fontSize: 13, color: Colors.grey),
            ),
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: _showLoginDialog,
              icon: const Icon(Icons.login),
              label: const Text('帳號密碼登入 / 註冊'),
            ),
          ],
        ),
      );
    }

    final q = _searchQuery.trim().toLowerCase();
    final String cleanQ = q.replaceAll('#', '');
    final bool isShowingAiResults = q.isNotEmpty && _aiSearchResults.isNotEmpty;

    // 支援標題、手動標籤與 AI 視覺情境描述（AI:...）的即時多維度過濾
    final List<MediaItem> filtered = isShowingAiResults
        ? _aiSearchResults
        : (cleanQ.isEmpty
            ? _myNotebookItems
            : _myNotebookItems.where((item) {
                final keywords = cleanQ
                    .split(RegExp(r'\s+'))
                    .where((k) => k.isNotEmpty)
                    .toList();
                final searchableBlob =
                    '${item.title} ${item.tags.join(' ')}'.toLowerCase();
                return keywords.every((kw) => searchableBlob.contains(kw));
              }).toList());

    final List<MediaItem> imageItems =
        filtered.where((e) => !e.isAudio).toList();
    final List<MediaItem> audioItems =
        filtered.where((e) => e.isAudio).toList();
    final List<MediaItem> activeGridItems =
        _notebookShowAudioOnly ? audioItems : imageItems;

    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(10, 6, 10, 0),
          child: Row(
            children: [
              ChoiceChip(
                label: Text('🖼️ 圖片 / 動圖 (${imageItems.length})',
                    style: const TextStyle(fontSize: 12)),
                selected: !_notebookShowAudioOnly,
                visualDensity: VisualDensity.compact,
                onSelected: (_) =>
                    setState(() => _notebookShowAudioOnly = false),
              ),
              const SizedBox(width: 8),
              ChoiceChip(
                label: Text('🎵 收藏音效 (${audioItems.length})',
                    style: const TextStyle(fontSize: 12)),
                selected: _notebookShowAudioOnly,
                visualDensity: VisualDensity.compact,
                onSelected: (_) =>
                    setState(() => _notebookShowAudioOnly = true),
              ),
            ],
          ),
        ),
        Container(
          margin: const EdgeInsets.fromLTRB(10, 6, 10, 4),
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
          decoration: BoxDecoration(
            color: isShowingAiResults
                ? Colors.cyan.withValues(alpha: 0.15)
                : Colors.deepOrange.withValues(alpha: 0.15),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(
              color: isShowingAiResults
                  ? Colors.cyanAccent.withValues(alpha: 0.5)
                  : Colors.deepOrange.withValues(alpha: 0.4),
            ),
          ),
          child: Wrap(
            spacing: 8,
            runSpacing: 6,
            crossAxisAlignment: WrapCrossAlignment.center,
            alignment: WrapAlignment.spaceBetween,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    isShowingAiResults ? Icons.auto_awesome : Icons.memory,
                    size: 18,
                    color: isShowingAiResults
                        ? Colors.cyanAccent
                        : Colors.greenAccent,
                  ),
                  const SizedBox(width: 6),
                  ConstrainedBox(
                    constraints: BoxConstraints(
                      maxWidth:
                          (MediaQuery.of(context).size.width - 60).clamp(160, 520),
                    ),
                    child: Text(
                      isShowingAiResults
                          ? (_aiExpandedHint.isNotEmpty
                              ? '🧠 MemeRAG 語意檢索（$_aiExpandedHint）'
                              : '🧠 MemeRAG 多模態語意檢索中')
                          : '拖曳傳 LINE • 點擊複製實體檔',
                      style: const TextStyle(fontSize: 11),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                ],
              ),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (isShowingAiResults)
                    TextButton.icon(
                      style: TextButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(horizontal: 8),
                      ),
                      onPressed: () {
                        _searchController.clear();
                        setState(() {
                          _searchQuery = '';
                          _aiSearchResults = [];
                          _aiExpandedHint = '';
                        });
                      },
                      icon: const Icon(Icons.close, size: 14),
                      label: const Text('清除', style: TextStyle(fontSize: 11)),
                    )
                  else
                    FilledButton(
                      style: FilledButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(horizontal: 10),
                      ),
                      onPressed: _pasteFromClipboardToNotebook,
                      child: const Text('貼上收錄', style: TextStyle(fontSize: 11)),
                    ),
                  const SizedBox(width: 6),
                  OutlinedButton.icon(
                    style: OutlinedButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(horizontal: 8),
                    ),
                    onPressed: _batchAnalyzeAllNotebookItems,
                    icon: const Icon(Icons.auto_awesome, size: 14),
                    label: const Text('AI 補掃舊圖',
                        style: TextStyle(fontSize: 11)),
                  ),
                ],
              ),
            ],
          ),
        ),
        if (_isAiSearching)
          const Expanded(
            child: Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  CircularProgressIndicator(),
                  SizedBox(height: 12),
                  Text('🧠 Gemini 正在進行語意聯想與畫面人物比對...'),
                ],
              ),
            ),
          )
        else if (_notebookShowAudioOnly)
          Expanded(
            child: audioItems.isEmpty
                ? Center(
                    child: Text(q.isEmpty
                        ? '小簿子尚未收藏任何音效，去「迷因語音」分頁點愛心收藏吧～'
                        : '找不到符合「$_searchQuery」的收藏音效'),
                  )
                : ListView.separated(
                    padding: const EdgeInsets.all(10),
                    itemCount: audioItems.length,
                    separatorBuilder: (_, __) => const SizedBox(height: 6),
                    itemBuilder: (context, index) {
                      final audio = audioItems[index];
                      final isPlaying = _playingAudioId == audio.id;
                      return Card(
                        color: Colors.grey.shade900,
                        child: ListTile(
                          leading: CircleAvatar(
                            backgroundColor: isPlaying
                                ? Colors.deepOrange
                                : Colors.grey.shade800,
                            child: Icon(
                              isPlaying ? Icons.stop : Icons.play_arrow,
                              color: Colors.white,
                            ),
                          ),
                          title: Text(
                            audio.title,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                          subtitle: Text(
                            '${audio.sourceName} • 點擊試聽 • 右側可複製 MP3 或轉 MP4',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(fontSize: 11),
                          ),
                          onTap: () => _safeToggleAudio(audio),
                          trailing: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              IconButton(
                                icon: const Icon(Icons.movie_filter_rounded,
                                    color: Colors.cyanAccent),
                                tooltip: '轉為有聲 MP4 貼至 LINE / IG / Messenger',
                                onPressed: () =>
                                    _copyAudioAsMp4ToClipboard(audio),
                              ),
                              IconButton(
                                icon: const Icon(Icons.copy_rounded),
                                tooltip: '複製 MP3（Discord 專用）',
                                onPressed: () =>
                                    _copyRelayFileToClipboard(audio),
                              ),
                              IconButton(
                                icon: const Icon(Icons.delete_outline,
                                    color: Colors.redAccent),
                                tooltip: '從小簿子移除',
                                onPressed: () =>
                                    _toggleFavoriteInNotebook(audio),
                              ),
                            ],
                          ),
                        ),
                      );
                    },
                  ),
          )
        else
          Expanded(
            child: activeGridItems.isEmpty
                ? Center(
                    child: Text(q.isEmpty
                        ? '小簿子圖片區目前是空的！按 Ctrl+V 貼上動圖、圖片或截圖吧～'
                        : '找不到符合「$_searchQuery」的圖片收藏，試試描述畫面人物或按 Enter 啟動 AI 語意搜尋'),
                  )
                : GridView.builder(
                    padding: const EdgeInsets.all(10),
                    gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                      crossAxisCount:
                          MediaQuery.of(context).size.width < 600 ? 2 : 3,
                      crossAxisSpacing: 8,
                      mainAxisSpacing: 8,
                      childAspectRatio: 0.74,
                    ),
                    itemCount: activeGridItems.length,
                    itemBuilder: (context, index) {
                      final item = activeGridItems[index];
                      final isPlaying = _playingAudioId == item.id;
                      // 畫面僅顯示使用者可見的標籤（隱藏 AI:... 索引字串以免撐破版面）
                      final visibleTags = item.tags
                          .where((t) => !t.startsWith('AI:'))
                          .toList();

                      return _buildSystemDraggableCard(
                        item: item,
                        child: InkWell(
                          onTap: () {
                            if (item.isAudio) {
                              _safeToggleAudio(item);
                            } else {
                              _copyRelayFileToClipboard(item);
                            }
                          },
                          onSecondaryTap: () =>
                              _editNotebookItemTagsAndTitle(item),
                          onLongPress: () =>
                              _editNotebookItemTagsAndTitle(item),
                          borderRadius: BorderRadius.circular(12),
                          child: Card(
                            clipBehavior: Clip.antiAlias,
                            color: Colors.grey.shade900,
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                Expanded(
                                  child: Container(
                                    color: Colors.black54,
                                    padding: const EdgeInsets.all(4),
                                    child: Stack(
                                      fit: StackFit.expand,
                                      children: [
                                        if (item.isAudio)
                                          Center(
                                            child: Column(
                                              mainAxisAlignment:
                                                  MainAxisAlignment.center,
                                              children: [
                                                CircleAvatar(
                                                  radius: 26,
                                                  backgroundColor: isPlaying
                                                      ? Colors.deepOrange
                                                      : Colors.grey.shade800,
                                                  child: Icon(
                                                    isPlaying
                                                        ? Icons.stop
                                                        : Icons.play_arrow,
                                                    size: 30,
                                                    color: Colors.white,
                                                  ),
                                                ),
                                                const SizedBox(height: 6),
                                                const Text('點擊試聽聲音',
                                                    style: TextStyle(
                                                        fontSize: 11,
                                                        color: Colors.orange)),
                                              ],
                                            ),
                                          )
                                        else if (item.url
                                            .toLowerCase()
                                            .contains('.mp4'))
                                          const Center(
                                            child: Column(
                                              mainAxisAlignment:
                                                  MainAxisAlignment.center,
                                              children: [
                                                Icon(Icons.movie_filter,
                                                    size: 46,
                                                    color: Colors.cyanAccent),
                                                SizedBox(height: 6),
                                                Text('動圖本體 (.mp4)\n拖曳或點擊傳送',
                                                    textAlign: TextAlign.center,
                                                    style: TextStyle(
                                                        fontSize: 11,
                                                        color:
                                                            Colors.cyanAccent)),
                                              ],
                                            ),
                                          )
                                        else if (item.isLocalFile &&
                                            File(item.url).existsSync())
                                          _HoverPlayMemeImage(
                                            imageUrl: item.url,
                                            staticUrl: item.url,
                                            isAnimated: item.isAnimated,
                                            isLocalFile: true,
                                          )
                                        else
                                          _HoverPlayMemeImage(
                                            imageUrl:
                                                _buildProxiedImageUrl(item.url),
                                            staticUrl: _buildProxiedImageUrl(
                                              item.url,
                                              staticFrame: true,
                                            ),
                                            isAnimated: item.isAnimated,
                                            isLocalFile: false,
                                          ),
                                        if (item.isAnimated)
                                          Positioned(
                                            top: 2,
                                            left: 2,
                                            child: Container(
                                              padding:
                                                  const EdgeInsets.symmetric(
                                                      horizontal: 5,
                                                      vertical: 2),
                                              decoration: BoxDecoration(
                                                color: Colors.black87,
                                                borderRadius:
                                                    BorderRadius.circular(4),
                                              ),
                                              child: const Text(
                                                '🎞️ 動圖',
                                                style: TextStyle(
                                                    fontSize: 9,
                                                    color: Colors.cyanAccent,
                                                    fontWeight:
                                                        FontWeight.bold),
                                              ),
                                            ),
                                          ),
                                        if (isShowingAiResults) ...[
                                          Positioned(
                                            bottom: 4,
                                            left: 4,
                                            child: Container(
                                              padding:
                                                  const EdgeInsets.symmetric(
                                                      horizontal: 5,
                                                      vertical: 2),
                                              decoration: BoxDecoration(
                                                color: Colors.cyan.shade900
                                                    .withValues(alpha: 0.9),
                                                borderRadius:
                                                    BorderRadius.circular(4),
                                              ),
                                              child: Text(
                                                _aiNotebookSimilarities[item.id]
                                                            ?.isNotEmpty ==
                                                        true
                                                    ? _aiNotebookSimilarities[
                                                        item.id]!
                                                    : '✨ AI',
                                                style: const TextStyle(
                                                    fontSize: 9,
                                                    color: Colors.cyanAccent,
                                                    fontWeight:
                                                        FontWeight.bold),
                                              ),
                                            ),
                                          ),
                                          if (_aiNotebookMatchReasons[item.id]
                                                  ?.isNotEmpty ==
                                              true)
                                            Positioned(
                                              bottom: 4,
                                              right: 4,
                                              child: _AiReasonBubbleButton(
                                                reason: _aiNotebookMatchReasons[
                                                    item.id]!,
                                                similarity:
                                                    _aiNotebookSimilarities[
                                                            item.id] ??
                                                        '',
                                              ),
                                            ),
                                        ] else if (item.isLocalFile)
                                          Positioned(
                                            bottom: 2,
                                            left: 2,
                                            child: Container(
                                              padding:
                                                  const EdgeInsets.symmetric(
                                                      horizontal: 4,
                                                      vertical: 2),
                                              decoration: BoxDecoration(
                                                color: Colors.black87,
                                                borderRadius:
                                                    BorderRadius.circular(4),
                                              ),
                                              child: const Text(
                                                '僅限此裝置取用',
                                                style: TextStyle(
                                                    fontSize: 9,
                                                    color: Colors.amber),
                                              ),
                                            ),
                                          ),
                                        if (!isShowingAiResults &&
                                            _mediaDistillStates
                                                .containsKey(item.id))
                                          Positioned(
                                            bottom: 4,
                                            right: 4,
                                            child: _buildDistillStatusBadge(
                                                item.id),
                                          ),
                                        Positioned(
                                          top: 2,
                                          right: 2,
                                          child: Row(
                                            mainAxisSize: MainAxisSize.min,
                                            children: [
                                              InkWell(
                                                onTap: () =>
                                                    _copyRelayFileToClipboard(
                                                        item),
                                                child: const CircleAvatar(
                                                  radius: 13,
                                                  backgroundColor:
                                                      Colors.black87,
                                                  child: Icon(
                                                      Icons.copy_rounded,
                                                      size: 14,
                                                      color:
                                                          Colors.greenAccent),
                                                ),
                                              ),
                                              if (!isShowingAiResults) ...[
                                                const SizedBox(width: 4),
                                                InkWell(
                                                  onTap: () =>
                                                      _deleteNotebookItem(item),
                                                  child: const CircleAvatar(
                                                    radius: 13,
                                                    backgroundColor:
                                                        Colors.redAccent,
                                                    child: Icon(
                                                        Icons.delete_forever,
                                                        size: 15,
                                                        color: Colors.white),
                                                  ),
                                                ),
                                              ],
                                            ],
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                                Padding(
                                  padding:
                                      const EdgeInsets.fromLTRB(8, 6, 8, 6),
                                  child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        item.isAudio
                                            ? '🎵 ${item.title}'
                                            : (item.isAnimated
                                                ? '🎞️ ${item.title}'
                                                : item.title),
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: const TextStyle(
                                          fontWeight: FontWeight.bold,
                                          fontSize: 12,
                                        ),
                                      ),
                                      if (visibleTags.isNotEmpty) ...[
                                        const SizedBox(height: 4),
                                        SizedBox(
                                          height: 18,
                                          child: ListView.separated(
                                            scrollDirection: Axis.horizontal,
                                            itemCount: visibleTags.length,
                                            separatorBuilder: (_, __) =>
                                                const SizedBox(width: 4),
                                            itemBuilder: (_, idx) => Container(
                                              padding:
                                                  const EdgeInsets.symmetric(
                                                      horizontal: 5,
                                                      vertical: 1),
                                              decoration: BoxDecoration(
                                                color: Colors.deepOrange
                                                    .withValues(alpha: 0.25),
                                                borderRadius:
                                                    BorderRadius.circular(4),
                                              ),
                                              child: Text(
                                                '#${visibleTags[idx]}',
                                                style: const TextStyle(
                                                    fontSize: 10,
                                                    color: Colors.orangeAccent),
                                              ),
                                            ),
                                          ),
                                        ),
                                      ],
                                    ],
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      );
                    },
                  ),
          ),
      ],
    );
  }

  Widget _buildAudioTab() {
    final isCompact = MediaQuery.of(context).size.width < 600;
    if (_isAudioLoading) {
      return const Center(child: CircularProgressIndicator());
    }
    if (_audios.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text(
                '目前未找到雲端音效，請在上方搜尋框輸入關鍵字或點擊重試！',
                textAlign: TextAlign.center,
                style: TextStyle(color: Colors.white70, fontSize: 13),
              ),
              const SizedBox(height: 10),
              ElevatedButton.icon(
                onPressed: () => _fetchAudios(isRefresh: true),
                icon: const Icon(Icons.refresh, size: 16),
                label: const Text('重新載入迷因語音'),
              ),
            ],
          ),
        ),
      );
    }

    return RefreshIndicator(
      onRefresh: () => _fetchAudios(isRefresh: true),
      child: Column(
        children: [
          Expanded(
            child: ListView.separated(
              controller: _audioScrollController,
              padding: const EdgeInsets.all(12),
              itemCount: _audios.length,
              separatorBuilder: (_, __) => const SizedBox(height: 8),
              itemBuilder: (context, index) {
                final audio = _audios[index];
                final isPlaying = _playingAudioId == audio.id;
                final isSaved =
                    _myNotebookItems.any((e) => e.url == audio.url);

                return Card(
                  margin: EdgeInsets.symmetric(
                    horizontal: isCompact ? 6 : 8,
                    vertical: isCompact ? 3 : 4,
                  ),
                  child: ListTile(
                    dense: isCompact,
                    visualDensity: isCompact
                        ? const VisualDensity(horizontal: -2, vertical: -2)
                        : VisualDensity.standard,
                    contentPadding: EdgeInsets.symmetric(
                      horizontal: isCompact ? 8 : 14,
                      vertical: isCompact ? 0 : 2,
                    ),
                    leading: CircleAvatar(
                      radius: isCompact ? 16 : 20,
                      backgroundColor:
                          isPlaying ? Colors.deepOrange : Colors.grey.shade800,
                      child: Icon(
                        isPlaying ? Icons.stop : Icons.play_arrow,
                        size: isCompact ? 18 : 22,
                        color: Colors.white,
                      ),
                    ),
                    title: Row(
                      children: [
                        Expanded(
                          child: Text(
                            audio.title,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(fontSize: isCompact ? 13 : 14),
                          ),
                        ),
                        const SizedBox(width: 6),
                        Container(
                          padding: const EdgeInsets.symmetric(
                              horizontal: 6, vertical: 2),
                          decoration: BoxDecoration(
                            color: audio.sourceName.contains('B站')
                                ? Colors.pinkAccent.withValues(alpha: 0.2)
                                : (audio.sourceName.contains('101')
                                    ? Colors.amber.withValues(alpha: 0.2)
                                    : (audio.sourceName.contains('Voicy')
                                        ? Colors.purpleAccent
                                            .withValues(alpha: 0.2)
                                        : Colors.cyanAccent
                                            .withValues(alpha: 0.18))),
                            borderRadius: BorderRadius.circular(6),
                          ),
                          child: Text(
                            audio.sourceName,
                            style: TextStyle(
                              fontSize: 10,
                              fontWeight: FontWeight.w600,
                              color: audio.sourceName.contains('B站')
                                  ? Colors.pinkAccent
                                  : (audio.sourceName.contains('101')
                                      ? Colors.amberAccent
                                      : (audio.sourceName.contains('Voicy')
                                          ? Colors.purpleAccent
                                          : Colors.cyanAccent)),
                            ),
                          ),
                        ),
                      ],
                    ),
                    subtitle: Text(
                      '點擊試聽 • Discord 複製 MP3 / 🎞️ 轉 MP4 貼 LINE・IG',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(fontSize: isCompact ? 11 : 12),
                    ),
                    onTap: () => _safeToggleAudio(audio),
                    trailing: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        IconButton(
                          icon: Icon(
                            isSaved ? Icons.favorite : Icons.favorite_border,
                            size: isCompact ? 18 : 22,
                            color: isSaved ? Colors.redAccent : Colors.white70,
                          ),
                          padding: isCompact
                              ? const EdgeInsets.all(4)
                              : const EdgeInsets.all(8),
                          constraints: isCompact
                              ? const BoxConstraints(minWidth: 30, minHeight: 30)
                              : null,
                          tooltip: '雲端收藏',
                          onPressed: () => _toggleFavoriteInNotebook(audio),
                        ),
                        IconButton(
                          icon: Icon(
                            Icons.movie_filter_rounded,
                            size: isCompact ? 18 : 22,
                            color: Colors.cyanAccent,
                          ),
                          padding: isCompact
                              ? const EdgeInsets.all(4)
                              : const EdgeInsets.all(8),
                          constraints: isCompact
                              ? const BoxConstraints(minWidth: 30, minHeight: 30)
                              : null,
                          tooltip: '轉為有聲 MP4 貼至 LINE / IG / Messenger',
                          onPressed: () => _copyAudioAsMp4ToClipboard(audio),
                        ),
                        IconButton(
                          icon: Icon(
                            Icons.copy_rounded,
                            size: isCompact ? 18 : 22,
                          ),
                          padding: isCompact
                              ? const EdgeInsets.all(4)
                              : const EdgeInsets.all(8),
                          constraints: isCompact
                              ? const BoxConstraints(minWidth: 30, minHeight: 30)
                              : null,
                          tooltip: '複製 MP3（Discord 專用）',
                          onPressed: () => _copyRelayFileToClipboard(audio),
                        ),
                      ],
                    ),
                  ),
                );
              },
            ),
          ),
          if (_isAudioLoadingMore)
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 8),
              child: CircularProgressIndicator(strokeWidth: 2),
            ),
        ],
      ),
    );
  }

  // =========================================================================
  // 5. Python MemeRAG 與前端 Gemini 混合語意搜尋
  // =========================================================================
  Future<List<MediaItem>> _fetchBingCandidates({
    required String queryStr,
    required int offset,
    required int count,
    required String fallbackTitle,
    required String sourceName,
    required bool forceAnimated,
    Map<String, String> extraParams = const {},
  }) async {
    final List<MediaItem> out = [];
    try {
      final params = <String, String>{
        'q': queryStr,
        'first': '${offset + 1}',
        'count': '$count',
        if (!forceAnimated) 'mkt': 'zh-TW',
        ...extraParams,
      };
      final bingUri = Uri.https('www.bing.com', '/images/async', params);
      final response = await http.get(bingUri, headers: {
        'User-Agent':
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36',
      }).timeout(const Duration(seconds: 9));

      if (response.statusCode == 200) {
        final html = utf8.decode(response.bodyBytes, allowMalformed: true);
        final regex = RegExp(
            r'murl&quot;:&quot;(https?://[^&]+?)&quot;.*?t&quot;:&quot;([^&]*?)&quot;');
        for (final match in regex.allMatches(html)) {
          final String imgUrl = match.group(1) ?? '';
          String title = match.group(2) ?? fallbackTitle;
          title = title.replaceAll(RegExp(r'<[^>]*>'), '').trim();
          if (imgUrl.isEmpty ||
              _brokenUrls.contains(imgUrl) ||
              imgUrl.contains('fbsbx.com')) {
            continue;
          }
          out.add(MediaItem(
            id: imgUrl,
            title: title.isEmpty ? fallbackTitle : title,
            url: imgUrl,
            sourceName: sourceName,
            isAnimated: forceAnimated || _detectAnimatedByUrl(imgUrl),
          ));
        }
      }
    } catch (_) {}
    return out;
  }

  void _autoIngestWebMemeInBackground(MediaItem item) {
    if (item.isLocalFile || item.isAudio || !item.url.startsWith('http')) {
      return;
    }
    if (_autoIngestedUrls.contains(item.url)) {
      return;
    }
    _autoIngestedUrls.add(item.url);

    final q = _searchQuery.trim();
    unawaited(() async {
      try {
        final uri = Uri.parse(item.url);
        final imgResp = await http.get(uri, headers: {
          'User-Agent':
              'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
          'Referer': '${uri.scheme}://${uri.host}/',
        }).timeout(const Duration(seconds: 10));
        if (imgResp.statusCode != 200 || imgResp.bodyBytes.isEmpty) return;

        final ext = item.isAnimated || _detectAnimatedByUrl(item.url)
            ? 'gif'
            : (item.url.toLowerCase().contains('.jpg') ||
                    item.url.toLowerCase().contains('.jpeg')
                ? 'jpg'
                : 'png');
        final filename = 'web_${item.url.hashCode.abs()}.$ext';
        final hint = q.isNotEmpty ? '$q ${item.title}'.trim() : item.title;

        final req = http.MultipartRequest(
          'POST',
          Uri.parse('$_ragBaseUrl/api/memes/upload'),
        );
        req.fields['user_hint'] = hint;
        req.fields['public_url'] = item.url;
        req.fields['source_type'] = 'knowledge_base';
        req.files.add(http.MultipartFile.fromBytes(
          'file',
          imgResp.bodyBytes,
          filename: filename,
        ));
        final streamed = await req.send().timeout(const Duration(seconds: 35));
        if (streamed.statusCode == 200) {
          final body = jsonDecode(await streamed.stream.bytesToString());
          final newId = (body['data']?['id'] ?? '').toString();
          if (q.isNotEmpty && newId.isNotEmpty) {
            await http
                .post(
                  Uri.parse('$_ragBaseUrl/api/memes/feedback'),
                  headers: {'Content-Type': 'application/json'},
                  body: jsonEncode({
                    'query': q,
                    'meme_id': newId,
                    'file_path': item.url,
                    'title': item.title,
                  }),
                )
                .timeout(const Duration(seconds: 4));
          }
          unawaited(_checkMemeRagHealth());
        }
      } catch (_) {}
    }());
  }

  Future<void> _showIngestKnowledgeUrlDialog() async {
    final urlCtrl = TextEditingController();
    final String? targetUrl = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('🧠 餵食梗知識網址（參考網址蒸餾）'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              '貼上 YouTube、Bilibili 影片或迷因百科／Threads／新聞網頁連結，AI 將自動觀看內容、抽取別名與情境並寫入知識庫：',
              style: TextStyle(fontSize: 12, color: Colors.grey),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: urlCtrl,
              autofocus: true,
              decoration: const InputDecoration(
                labelText: '參考網址 (https://...)',
                hintText: 'https://www.youtube.com/watch?v=...',
                prefixIcon: Icon(Icons.link),
                border: OutlineInputBorder(),
              ),
              onSubmitted: (val) => Navigator.pop(ctx, val.trim()),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('取消'),
          ),
          FilledButton.icon(
            onPressed: () => Navigator.pop(ctx, urlCtrl.text.trim()),
            icon: const Icon(Icons.auto_awesome, size: 16),
            label: const Text('開始學習'),
          ),
        ],
      ),
    );

    if (targetUrl == null || targetUrl.isEmpty || !mounted) return;

    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        duration: Duration(seconds: 6),
        content: Text('🧠 AI 正在觀看並學習新梗...'),
      ),
    );

    try {
      final resp = await http
          .post(
            Uri.parse('$_ragBaseUrl/api/knowledge/ingest_url'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'url': targetUrl,
              'user_id': _currentUserAccount ?? 'default',
            }),
          )
          .timeout(const Duration(seconds: 90));

      if (!mounted) return;
      if (resp.statusCode == 200) {
        final data = jsonDecode(utf8.decode(resp.bodyBytes));
        final String canonicalName = (data['canonical_name'] ?? '').toString();
        final List<dynamic> aliases =
            data['zh_aliases'] ?? data['aliases'] ?? [];
        final List<dynamic> scenarios = data['scenarios'] ?? [];
        final int importedCount = (data['imported_examples_count'] ?? 0) is int
            ? data['imported_examples_count'] as int
            : 0;
        final String lore = (data['origin_lore'] ?? '').toString();
        unawaited(_checkMemeRagHealth());
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            duration: const Duration(seconds: 7),
            content: Text(
              '🎉 學習完成！${canonicalName.isNotEmpty ? "【$canonicalName】" : ""}'
              '${importedCount > 0 ? "（匯入 $importedCount 張範例圖）" : ""}\n'
              '別名：${aliases.take(4).join("、")}\n'
              '${lore.isNotEmpty ? "出處：$lore" : "情境：${scenarios.take(3).join("、")}"}',
            ),
          ),
        );
      } else {
        final err = jsonDecode(utf8.decode(resp.bodyBytes));
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('⚠️ 知識蒸餾失敗：${err['detail'] ?? resp.body}'),
          ),
        );
      }
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('⚠️ 無法連線至後端知識蒸餾服務：$e')),
      );
    }
  }

  Future<void> _loadSavedApiKeys() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/api_keys_config.json');
      if (!await file.exists()) return;
      final data = jsonDecode(await file.readAsString());
      final savedGemini = (data['gemini_api_key'] ?? '').toString().trim();
      final savedGiphy = (data['giphy_api_key'] ?? '').toString().trim();
      final savedRagUrl = (data['rag_base_url'] ?? '').toString().trim();
      final savedAutoMinimize = data['auto_minimize_after_copy'];
      if (!mounted) return;
      setState(() {
        _customGeminiApiKey = savedGemini;
        _giphyApiKey = savedGiphy;
        if (savedAutoMinimize is bool) {
          _autoMinimizeAfterCopy = savedAutoMinimize;
        }
        if (savedRagUrl.startsWith('http://') ||
            savedRagUrl.startsWith('https://')) {
          _ragBaseUrl = savedRagUrl.replaceAll(RegExp(r'/+$'), '');
        }
      });
      if (savedGemini.isNotEmpty || savedGiphy.isNotEmpty) {
        unawaited(_syncKeysToBackend(
          geminiKey: savedGemini.isNotEmpty ? savedGemini : null,
          giphyKey: savedGiphy.isNotEmpty ? savedGiphy : null,
        ));
      }
    } catch (_) {}
  }

  Future<void> _syncKeysToBackend({
    String? geminiKey,
    String? giphyKey,
  }) async {
    try {
      await http
          .post(
            Uri.parse('$_ragBaseUrl/api/config/keys'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              if (geminiKey != null) 'gemini_api_key': geminiKey,
              if (giphyKey != null) 'giphy_api_key': giphyKey,
            }),
          )
          .timeout(const Duration(seconds: 4));
    } catch (_) {}
  }

  Future<void> _showHealthDiagnosticsDialog() async {
    await _checkMemeRagHealth();
    bool? deepWebOk;
    bool? deepSoundsOk;
    if (_isRagConnected) {
      try {
        final deepResp = await http
            .get(Uri.parse('$_ragBaseUrl/api/health?deep=1'))
            .timeout(const Duration(seconds: 5));
        if (deepResp.statusCode == 200) {
          final d = jsonDecode(utf8.decode(deepResp.bodyBytes));
          deepWebOk = d['web_image_ok'] == true;
          deepSoundsOk = d['sounds_ok'] == true;
        }
      } catch (_) {
        deepWebOk = false;
        deepSoundsOk = false;
      }
    }
    if (!mounted) return;
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Row(
          children: [
            Icon(Icons.monitor_heart_outlined,
                color: Colors.greenAccent, size: 22),
            SizedBox(width: 8),
            Text('MemeRAG Demo 健康狀態檢查', style: TextStyle(fontSize: 16)),
          ],
        ),
        content: SizedBox(
          width: 390,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              _buildHealthRow(
                '後端連線狀態',
                _isRagConnected ? '已連線 ($_ragBaseUrl)' : '離線 ($_ragBaseUrl)',
                _isRagConnected,
              ),
              const SizedBox(height: 8),
              _buildHealthRow(
                '已載入向量知識庫',
                '$_ragMemeCount 筆${_isRagFinetuned ? "（已微調 BGE）" : ""}',
                _isRagConnected && _ragMemeCount > 0,
              ),
              const SizedBox(height: 8),
              _buildHealthRow(
                '線上搜圖通道',
                !_isRagConnected
                    ? '待機中'
                    : (deepWebOk == true
                        ? 'Google / Bing 外網實測暢通'
                        : '後端無法連上外部搜圖網站'),
                _isRagConnected && deepWebOk == true,
              ),
              const SizedBox(height: 8),
              _buildHealthRow(
                '線上音效通道 (Myinstants)',
                !_isRagConnected
                    ? '備援模式'
                    : (deepSoundsOk == true
                        ? 'Myinstants 外網實測暢通 + MP4 轉碼就緒'
                        : 'Myinstants 無法連線或被阻擋'),
                _isRagConnected && deepSoundsOk == true,
              ),
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('關閉'),
          ),
          ElevatedButton.icon(
            icon: const Icon(Icons.refresh, size: 16),
            label: const Text('重新檢測'),
            onPressed: () async {
              Navigator.pop(ctx);
              await _showHealthDiagnosticsDialog();
            },
          ),
        ],
      ),
    );
  }

  Widget _buildHealthRow(String label, String detail, bool ok) {
    return Row(
      children: [
        Icon(
          ok ? Icons.check_circle : Icons.error_outline,
          size: 18,
          color: ok ? Colors.greenAccent : Colors.orangeAccent,
        ),
        const SizedBox(width: 8),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(label,
                  style: const TextStyle(
                      fontSize: 13, fontWeight: FontWeight.w600)),
              Text(detail,
                  style: const TextStyle(fontSize: 11, color: Colors.white70)),
            ],
          ),
        ),
      ],
    );
  }

  Future<void> _showApiKeySettingsDialog() async {
    final geminiCtrl = TextEditingController(
      text: _customGeminiApiKey.isNotEmpty ? _customGeminiApiKey : _geminiApiKey,
    );
    final giphyCtrl = TextEditingController(text: _giphyApiKey);
    final ragUrlCtrl = TextEditingController(text: _ragBaseUrl);

    String urlError = '';
    bool autoMinimizeDraft = _autoMinimizeAfterCopy;
    final saved = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDialogState) => AlertDialog(
          title: const Text('⚙️ API Key 與中心伺服器設定'),
          content: SizedBox(
            width: 380,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  '設定儲存於本機；若連向遠端中心伺服器，則由伺服器統一執行搜圖與模型推論。',
                  style: TextStyle(fontSize: 12, color: Colors.white70),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: ragUrlCtrl,
                  decoration: InputDecoration(
                    labelText: 'MemeRAG 伺服器網址',
                    hintText: 'http://127.0.0.1:8000 或 https://api.example.com',
                    border: const OutlineInputBorder(),
                    isDense: true,
                    errorText: urlError.isEmpty ? null : urlError,
                  ),
                  onChanged: (_) {
                    if (urlError.isNotEmpty) {
                      setDialogState(() => urlError = '');
                    }
                  },
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: geminiCtrl,
                  decoration: const InputDecoration(
                    labelText: 'Gemini API Key（選填，中心伺服器已內建）',
                    hintText: 'AQ... 或 AIzaSy...',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                  obscureText: true,
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: giphyCtrl,
                  decoration: const InputDecoration(
                    labelText: 'GIPHY API Key（選填）',
                    hintText: '填入後啟用 GIPHY 高速無損 GIF 檢索通道',
                    border: OutlineInputBorder(),
                    isDense: true,
                  ),
                  obscureText: true,
                ),
                const SizedBox(height: 8),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  dense: true,
                  title: const Text('複製後自動縮小視窗',
                      style: TextStyle(fontSize: 13)),
                  subtitle: const Text(
                    '支援全局熱鍵 Alt + Q 隨時喚出／隱藏搜尋視窗',
                    style: TextStyle(fontSize: 11, color: Colors.white60),
                  ),
                  value: autoMinimizeDraft,
                  onChanged: (v) =>
                      setDialogState(() => autoMinimizeDraft = v),
                ),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx, false),
              child: const Text('取消'),
            ),
            ElevatedButton(
              onPressed: () {
                var raw = ragUrlCtrl.text.trim().replaceAll(RegExp(r'/+$'), '');
                if (raw.isEmpty) {
                  ragUrlCtrl.text = _defaultRagBaseUrl;
                  Navigator.pop(ctx, true);
                  return;
                }
                if (!raw.startsWith('http://') && !raw.startsWith('https://')) {
                  final isLocalAddr = raw.startsWith('127.0.0.1') ||
                      raw.startsWith('localhost') ||
                      raw.startsWith('192.168.') ||
                      raw.startsWith('10.');
                  raw = '${isLocalAddr ? 'http' : 'https'}://$raw';
                  ragUrlCtrl.text = raw;
                }
                final parsed = Uri.tryParse(raw);
                if (parsed == null || parsed.host.isEmpty) {
                  setDialogState(
                      () => urlError = '網址格式無效，請輸入完整 http:// 或 https:// 網址');
                  return;
                }
                Navigator.pop(ctx, true);
              },
              child: const Text('儲存並同步'),
            ),
          ],
        ),
      ),
    );

    if (saved == true) {
      final newGemini = geminiCtrl.text.trim();
      final newGiphy = giphyCtrl.text.trim();
      final rawUrl = ragUrlCtrl.text.trim().replaceAll(RegExp(r'/+$'), '');
      final newRagUrl = (rawUrl.startsWith('http://') ||
              rawUrl.startsWith('https://'))
          ? rawUrl
          : _defaultRagBaseUrl;
      try {
        final dir = await getApplicationDocumentsDirectory();
        final file = File('${dir.path}/api_keys_config.json');
        await file.writeAsString(jsonEncode({
          'gemini_api_key': newGemini,
          'giphy_api_key': newGiphy,
          'rag_base_url': newRagUrl,
          'auto_minimize_after_copy': autoMinimizeDraft,
        }));
      } catch (_) {}
      _healthConsecutiveFailures = 0;
      if (mounted) {
        setState(() {
          _customGeminiApiKey = newGemini;
          _giphyApiKey = newGiphy;
          _ragBaseUrl = newRagUrl;
          _autoMinimizeAfterCopy = autoMinimizeDraft;
          _isRagConnected = false;
        });
      }
      await _checkMemeRagHealth();
      await _syncKeysToBackend(
        geminiKey: newGemini.isNotEmpty ? newGemini : null,
        giphyKey: newGiphy,
      );
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              _isRagConnected
                  ? '✅ 已儲存並成功連線：$newRagUrl${newGiphy.isNotEmpty ? "（已啟用 GIPHY）" : ""}'
                  : '⚠️ 設定已儲存，但目前無法連線至 $newRagUrl（請檢查網址或主機是否已啟動）',
            ),
            duration: const Duration(seconds: 4),
          ),
        );
      }
    }
    geminiCtrl.dispose();
    giphyCtrl.dispose();
    ragUrlCtrl.dispose();
  }

  String _normalizeBackendAssetUrl(String rawUrl) {
    final trimmed = rawUrl.trim();
    if (trimmed.isEmpty) return trimmed;
    if (trimmed.startsWith('/api/')) {
      return '$_ragBaseUrl$trimmed';
    }
    if (trimmed.startsWith('http://127.0.0.1:8000/api/')) {
      return '$_ragBaseUrl${trimmed.substring('http://127.0.0.1:8000'.length)}';
    }
    if (trimmed.startsWith('http://localhost:8000/api/')) {
      return '$_ragBaseUrl${trimmed.substring('http://localhost:8000'.length)}';
    }
    return trimmed;
  }

  String _buildProxiedImageUrl(String rawUrl, {bool staticFrame = false}) {
    final normalized = _normalizeBackendAssetUrl(rawUrl);
    final lower = normalized.toLowerCase();
    if (lower.contains('giphy.com') || lower.contains('supabase.co')) {
      return normalized;
    }
    if (!_isRagConnected ||
        !normalized.startsWith('http') ||
        normalized.startsWith('$_ragBaseUrl/api/')) {
      return normalized;
    }
    final thumb = _webThumbnailUrls[rawUrl] ?? _webThumbnailUrls[normalized] ?? '';
    final buffer = StringBuffer(
      '$_ragBaseUrl/api/web/image_proxy?url=${Uri.encodeComponent(normalized)}',
    );
    if (staticFrame) buffer.write('&static_frame=1');
    if (thumb.isNotEmpty) buffer.write('&thumb=${Uri.encodeComponent(thumb)}');
    return buffer.toString();
  }

  Future<void> _checkMemeRagHealth() async {
    try {
      final resp = await http
          .get(Uri.parse('$_ragBaseUrl/api/health'))
          .timeout(const Duration(seconds: 5));
      if (resp.statusCode == 200) {
        final data = jsonDecode(utf8.decode(resp.bodyBytes));
        _healthConsecutiveFailures = 0;
        if (!mounted) return;
        setState(() {
          _isRagConnected = true;
          _isRagWarmingUp = false;
          _isRagFinetuned = data['is_finetuned'] == true;
          _ragMemeCount = (data['meme_count'] ?? 0) is int
              ? data['meme_count'] as int
              : int.tryParse('${data['meme_count']}') ?? 0;
        });
        return;
      }
    } catch (_) {}
    _healthConsecutiveFailures++;
    if (mounted && _isRagConnected && _healthConsecutiveFailures >= 2) {
      setState(() => _isRagConnected = false);
    }
  }

  Future<void> _sendFavoriteTrainingFeedback({
    required String query,
    required MediaItem item,
    required bool isPositive,
  }) async {
    try {
      await http
          .post(
            Uri.parse('$_ragBaseUrl/api/feedback/click'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'query': query,
              'title': item.title,
              'description': item.tags
                  .where((t) => t.trim().isNotEmpty)
                  .join(', '),
              'url': item.fullUrl ?? item.url,
              'is_positive': isPositive,
            }),
          )
          .timeout(const Duration(seconds: 5));
    } catch (_) {}
  }

  void _sendMemeRagFeedback(MediaItem item) {
    final q = _searchQuery.trim();
    if (q.isEmpty) return;
    unawaited(() async {
      try {
        await http
            .post(
              Uri.parse('$_ragBaseUrl/api/memes/feedback'),
              headers: {'Content-Type': 'application/json'},
              body: jsonEncode({
                'query': q,
                'meme_id': item.id,
                'file_path': item.url,
                'title': item.title,
              }),
            )
            .timeout(const Duration(seconds: 4));
      } catch (_) {}
    }());
  }

  Future<void> _searchWithMemeRag(String query) async {
    final q = query.trim();
    if (q.isEmpty) {
      setState(() {
        _aiSearchResults = [];
        _aiExpandedHint = '';
      });
      return;
    }
    setState(() => _isAiSearching = true);
    try {
      final allowedRefs = <String>{
        for (final item in _myNotebookItems) ...[
          if (item.id.trim().isNotEmpty) item.id.trim(),
          if (item.url.trim().isNotEmpty) item.url.trim(),
        ],
      }.toList();
      final uri = Uri.parse('$_ragBaseUrl/api/memes/search');
      final resp = await http
          .post(
            uri,
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'q': q,
              'top_k': 6,
              'scope': 'notebook',
              'item_ids': allowedRefs,
            }),
          )
          .timeout(const Duration(seconds: 25));
      if (resp.statusCode == 200) {
        final data = jsonDecode(utf8.decode(resp.bodyBytes));
        final List<dynamic> list = data['results'] ?? [];
        final List<dynamic> expKws = data['expanded_keywords'] ?? [];
        final String expHint = expKws.isNotEmpty
            ? expKws.join('、')
            : (data['expanded_query'] ?? '').toString();
        if (list.isNotEmpty) {
          _aiNotebookMatchReasons.clear();
          _aiNotebookSimilarities.clear();
          final seenMediaKeys = <String>{};
          final dedupedHits = <MediaItem>[];
          for (final hit in list) {
            final path = (hit['file_path'] ?? '').toString();
            final itemId = (hit['id'] ?? path).toString();
            final mediaKey = path.trim().isNotEmpty
                ? path.trim().toLowerCase()
                : itemId;
            if (!seenMediaKeys.add(mediaKey)) continue;

            final double simVal = (hit['similarity'] ?? 0.0) is num
                ? (hit['similarity'] as num).toDouble()
                : 0.0;
            final int simRounded = (simVal * 100).round();
            if (simRounded <= 0) continue;
            final simPct = '$simRounded%';
            final reason = (hit['match_reason'] ?? '').toString();
            final meta = hit['metadata'] is Map
                ? Map<String, dynamic>.from(hit['metadata'] as Map)
                : <String, dynamic>{};
            final ocr = (meta['ocr_and_lyrics'] ?? '').toString().trim();
            final aliases =
                (meta['community_aliases'] ?? '').toString().trim();
            final firstAlias = aliases
                .split(RegExp(r'[,，]'))
                .map((e) => e.trim())
                .firstWhere((e) => e.isNotEmpty, orElse: () => '');
            final cleanTitle = (ocr.isNotEmpty && ocr != '無')
                ? ocr
                : (firstAlias.isNotEmpty
                    ? firstAlias
                    : path.split(RegExp(r'[\\/]')).last);
            if (reason.isNotEmpty) {
              _aiNotebookMatchReasons[itemId] = reason;
            }
            _aiNotebookSimilarities[itemId] = simPct;
            final isRemote = path.startsWith('http');
            dedupedHits.add(MediaItem(
              id: itemId,
              title: cleanTitle,
              url: path,
              sourceName: 'MemeRAG AI 檢索',
              isLocalFile: !isRemote,
              isAnimated: _detectAnimatedByUrl(path),
            ));
          }
          setState(() {
            _aiExpandedHint = expHint;
            _aiSearchResults = dedupedHits;
          });
          return;
        }
      }
    } catch (_) {
      // 若本機 Python 後端未啟動，自動切換為前端內建的 AI 視覺描述與語意關鍵字聯想檢索
    } finally {
      if (mounted) setState(() => _isAiSearching = false);
    }

    // 前端兜底語意過濾（同時比對標題、手動標籤與 AI 視覺畫面描述）
    final keywords = q
        .toLowerCase()
        .replaceAll('#', '')
        .split(RegExp(r'\s+'))
        .where((k) => k.isNotEmpty)
        .toList();
    setState(() {
      _aiSearchResults = _myNotebookItems.where((item) {
        final blob = '${item.title} ${item.tags.join(' ')}'.toLowerCase();
        return keywords.any((kw) => blob.contains(kw));
      }).toList();
    });
  }

  Future<void> _syncFileToMemeRag(File file, {String userHint = ''}) async {
    try {
      final req = http.MultipartRequest(
        'POST',
        Uri.parse('$_ragBaseUrl/api/memes/upload'),
      );
      req.fields['user_hint'] = userHint;
      req.fields['source_type'] = 'notebook';
      req.files.add(await http.MultipartFile.fromPath('file', file.path));
      final streamed = await req.send().timeout(const Duration(seconds: 30));
      if (streamed.statusCode == 200 && mounted) {
        unawaited(_checkMemeRagHealth());
        String snackMsg = '🧠 Gemini 已完成多模態語意與社群別名入庫！';
        try {
          final body = jsonDecode(await streamed.stream.bytesToString());
          final data = body['data'];
          if (data is Map && data['deduplicated'] == true) {
            final serverMsg = (data['message'] ?? '').toString().trim();
            if (serverMsg.isNotEmpty) snackMsg = 'ℹ️ $serverMsg';
          }
        } catch (_) {}
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text(snackMsg)),
        );
      }
    } catch (_) {}
  }

  Future<void> _syncBytesToMemeRag(
    Uint8List bytes, {
    required String filename,
    required String publicUrl,
    String userHint = '',
  }) async {
    try {
      final req = http.MultipartRequest(
        'POST',
        Uri.parse('$_ragBaseUrl/api/memes/upload'),
      );
      req.fields['user_hint'] = userHint;
      req.fields['public_url'] = publicUrl;
      req.fields['source_type'] = 'notebook';
      req.files.add(http.MultipartFile.fromBytes(
        'file',
        bytes,
        filename: filename,
      ));
      final streamed = await req.send().timeout(const Duration(seconds: 30));
      if (streamed.statusCode == 200 && mounted) {
        unawaited(_checkMemeRagHealth());
        String snackMsg = '🧠 Gemini 已同步將雲端梗圖與標籤建立 AI 搜尋索引！';
        try {
          final body = jsonDecode(await streamed.stream.bytesToString());
          final data = body['data'];
          if (data is Map && data['deduplicated'] == true) {
            final serverMsg = (data['message'] ?? '').toString().trim();
            if (serverMsg.isNotEmpty) snackMsg = 'ℹ️ $serverMsg';
          }
        } catch (_) {}
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text(snackMsg)),
        );
      }
    } catch (_) {}
  }
}

/// 限制同時解碼首幀與下載縮圖的並發數量（最多 3 張），避免多張動圖同時搶佔 UI 主執行緒。
class _DecodeSemaphore {
  final int maxConcurrent;
  int _active = 0;
  final List<Completer<void>> _waiters = [];

  _DecodeSemaphore(this.maxConcurrent);

  Future<void> acquire() async {
    if (_active < maxConcurrent) {
      _active++;
      return;
    }
    final completer = Completer<void>();
    _waiters.add(completer);
    await completer.future;
  }

  void release() {
    if (_waiters.isNotEmpty) {
      final next = _waiters.removeAt(0);
      next.complete();
    } else if (_active > 0) {
      _active--;
    }
  }
}

final _DecodeSemaphore _imageDecodeSemaphore = _DecodeSemaphore(3);

/// 動圖懸停播放元件：預設僅顯示首幀或靜態縮圖，滑鼠懸停時才解碼並播放完整動圖，
/// 確保任何時刻 GPU 最多只解碼 1 張動圖，避免 Windows D3D11 TDR 閃退。
class _HoverPlayMemeImage extends StatefulWidget {
  final String imageUrl;
  final String staticUrl;
  final bool isAnimated;
  final bool isLocalFile;
  final VoidCallback? onBroken;

  const _HoverPlayMemeImage({
    required this.imageUrl,
    required this.staticUrl,
    required this.isAnimated,
    required this.isLocalFile,
    this.onBroken,
  });

  @override
  State<_HoverPlayMemeImage> createState() => _HoverPlayMemeImageState();
}

class _HoverPlayMemeImageState extends State<_HoverPlayMemeImage> {
  bool _isHovered = false;
  bool _primaryFailed = false;
  bool _reportedBroken = false;
  ui.Image? _firstFrameImage;
  Uint8List? _staticImageBytes;
  bool _isLoadingFirstFrame = false;
  bool _firstFrameFailed = false;

  @override
  void initState() {
    super.initState();
    if (widget.isAnimated) {
      unawaited(_loadFirstStaticFrame());
    } else if (!widget.isLocalFile) {
      unawaited(_loadStaticNetworkImageWithTimeout());
    }
  }

  @override
  void didUpdateWidget(covariant _HoverPlayMemeImage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.imageUrl != widget.imageUrl ||
        oldWidget.staticUrl != widget.staticUrl ||
        oldWidget.isAnimated != widget.isAnimated ||
        oldWidget.isLocalFile != widget.isLocalFile) {
      _primaryFailed = false;
      _firstFrameFailed = false;
      _reportedBroken = false;
      _isHovered = false;
      _staticImageBytes = null;
      final old = _firstFrameImage;
      _firstFrameImage = null;
      old?.dispose();
      if (widget.isAnimated) {
        unawaited(_loadFirstStaticFrame());
      } else if (!widget.isLocalFile) {
        unawaited(_loadStaticNetworkImageWithTimeout());
      }
    }
  }

  @override
  void dispose() {
    _firstFrameImage?.dispose();
    _firstFrameImage = null;
    _staticImageBytes = null;
    super.dispose();
  }

  void _notifyBrokenOnce() {
    if (_reportedBroken) return;
    _reportedBroken = true;
    widget.onBroken?.call();
  }

  Future<void> _loadStaticNetworkImageWithTimeout() async {
    if (_isLoadingFirstFrame) return;
    _isLoadingFirstFrame = true;
    await _imageDecodeSemaphore.acquire();
    try {
      final urlsToTry = <String>[
        if (widget.staticUrl.isNotEmpty) widget.staticUrl,
        if (widget.imageUrl.isNotEmpty && widget.imageUrl != widget.staticUrl)
          widget.imageUrl,
      ];
      for (final targetUrl in urlsToTry) {
        try {
          final resp = await http
              .get(Uri.parse(targetUrl))
              .timeout(const Duration(seconds: 10));
          if (!mounted) return;
          if (resp.statusCode == 200 && resp.bodyBytes.isNotEmpty) {
            setState(() {
              _staticImageBytes = resp.bodyBytes;
              _firstFrameFailed = false;
            });
            return;
          }
        } catch (_) {}
      }
      if (mounted) setState(() => _firstFrameFailed = true);
    } finally {
      _imageDecodeSemaphore.release();
      _isLoadingFirstFrame = false;
    }
  }

  Future<void> _loadFirstStaticFrame() async {
    if (_isLoadingFirstFrame) return;
    _isLoadingFirstFrame = true;
    await _imageDecodeSemaphore.acquire();
    try {
      Uint8List? bytes;
      if (widget.isLocalFile) {
        final f = File(widget.imageUrl);
        if (await f.exists()) {
          bytes = await f.readAsBytes();
        }
      } else {
        final urlsToTry = <String>[
          if (widget.staticUrl.isNotEmpty) widget.staticUrl,
          if (widget.imageUrl.isNotEmpty && widget.imageUrl != widget.staticUrl)
            widget.imageUrl,
        ];
        for (final targetUrl in urlsToTry) {
          try {
            final resp = await http
                .get(Uri.parse(targetUrl))
                .timeout(const Duration(seconds: 10));
            if (resp.statusCode == 200 && resp.bodyBytes.isNotEmpty) {
              bytes = resp.bodyBytes;
              break;
            }
          } catch (_) {}
        }
      }
      if (bytes == null || bytes.isEmpty) {
        if (mounted) setState(() => _firstFrameFailed = true);
        return;
      }
      final codec = await ui.instantiateImageCodec(
        bytes,
        targetWidth: 320,
      );
      final frameInfo = await codec.getNextFrame();
      codec.dispose();
      if (!mounted) {
        frameInfo.image.dispose();
        return;
      }
      final old = _firstFrameImage;
      setState(() {
        _firstFrameImage = frameInfo.image;
        _firstFrameFailed = false;
      });
      old?.dispose();
    } catch (_) {
      if (mounted) setState(() => _firstFrameFailed = true);
    } finally {
      _imageDecodeSemaphore.release();
      _isLoadingFirstFrame = false;
    }
  }

  Widget _buildErrorPlaceholder() {
    return Center(
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Icon(
            widget.isAnimated
                ? Icons.gif_box_outlined
                : Icons.broken_image_outlined,
            size: 32,
            color: Colors.grey.shade500,
          ),
          const SizedBox(height: 4),
          Text(
            widget.isAnimated ? '動圖幀解碼略過' : '圖片載入失敗',
            style: TextStyle(
              fontSize: 10,
              color: Colors.grey.shade500,
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final bool shouldPlayAnimated =
        widget.isAnimated && _isHovered && !_primaryFailed;

    Widget content;
    if (widget.isAnimated && !shouldPlayAnimated) {
      if (_firstFrameImage != null) {
        content = RawImage(
          image: _firstFrameImage,
          fit: BoxFit.contain,
        );
      } else if (_firstFrameFailed) {
        _notifyBrokenOnce();
        content = _buildErrorPlaceholder();
      } else {
        content = const Center(
          child: CircularProgressIndicator(strokeWidth: 2),
        );
      }
    } else if (widget.isLocalFile) {
      content = Image.file(
        File(widget.imageUrl),
        cacheWidth: 320,
        fit: BoxFit.contain,
        errorBuilder: (_, __, ___) {
          _notifyBrokenOnce();
          return _buildErrorPlaceholder();
        },
      );
    } else if (!widget.isAnimated) {
      if (_staticImageBytes != null) {
        content = Image.memory(
          _staticImageBytes!,
          cacheWidth: 320,
          fit: BoxFit.contain,
          errorBuilder: (_, __, ___) {
            _notifyBrokenOnce();
            return _buildErrorPlaceholder();
          },
        );
      } else if (_firstFrameFailed) {
        _notifyBrokenOnce();
        content = _buildErrorPlaceholder();
      } else {
        content = const Center(
          child: CircularProgressIndicator(strokeWidth: 2),
        );
      }
    } else {
      final String targetUrl = widget.imageUrl;
      content = Image.network(
        targetUrl,
        key: ValueKey<String>(targetUrl),
        cacheWidth: 320,
        fit: BoxFit.contain,
        loadingBuilder: (context, child, progress) {
          if (progress == null) return child;
          return const Center(
            child: CircularProgressIndicator(strokeWidth: 2),
          );
        },
        errorBuilder: (_, __, ___) {
          if (widget.isAnimated && widget.staticUrl != widget.imageUrl) {
            WidgetsBinding.instance.addPostFrameCallback((_) {
              if (mounted) setState(() => _primaryFailed = true);
            });
            return const Center(
              child: CircularProgressIndicator(strokeWidth: 2),
            );
          }
          _notifyBrokenOnce();
          return _buildErrorPlaceholder();
        },
      );
    }

    return MouseRegion(
      onEnter: (_) {
        if (widget.isAnimated && !_isHovered) {
          setState(() => _isHovered = true);
        }
      },
      onExit: (_) {
        if (widget.isAnimated && _isHovered) {
          setState(() => _isHovered = false);
        }
      },
      child: Stack(
        fit: StackFit.expand,
        children: [
          content,
          if (widget.isAnimated && !_isHovered)
            Positioned(
              bottom: 4,
              left: 4,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.72),
                  borderRadius: BorderRadius.circular(4),
                  border: Border.all(
                    color: Colors.cyanAccent.withValues(alpha: 0.45),
                    width: 0.6,
                  ),
                ),
                child: const Text(
                  'GIF',
                  style: TextStyle(
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    color: Colors.cyanAccent,
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }
}

/// 精簡的「AI 命中理由」觸發小按鈕與邊界自適應浮動氣泡卡片
class _AiReasonBubbleButton extends StatefulWidget {
  final String reason;
  final String similarity;

  const _AiReasonBubbleButton({
    required this.reason,
    this.similarity = '',
  });

  @override
  State<_AiReasonBubbleButton> createState() => _AiReasonBubbleButtonState();
}

class _AiReasonBubbleButtonState extends State<_AiReasonBubbleButton> {
  OverlayEntry? _overlayEntry;

  @override
  void dispose() {
    _removeOverlay();
    super.dispose();
  }

  void _removeOverlay() {
    _overlayEntry?.remove();
    _overlayEntry = null;
  }

  void _toggleBubble() {
    if (_overlayEntry != null) {
      _removeOverlay();
      return;
    }

    final RenderBox? renderBox = context.findRenderObject() as RenderBox?;
    if (renderBox == null || !renderBox.hasSize) return;
    final OverlayState overlay = Overlay.of(context);
    final Size screenSize = MediaQuery.of(context).size;
    final Offset topLeft = renderBox.localToGlobal(Offset.zero);
    final Size btnSize = renderBox.size;

    const double bubbleWidth = 248.0;
    const double margin = 10.0;

    // 靠右邊緣時往左彈出，否則往右彈出，避免超出視窗
    final bool openLeft =
        topLeft.dx + btnSize.width + 8 + bubbleWidth > screenSize.width - margin;
    final double left = openLeft
        ? (topLeft.dx - bubbleWidth - 8)
            .clamp(margin, screenSize.width - bubbleWidth - margin)
        : (topLeft.dx + btnSize.width + 8)
            .clamp(margin, screenSize.width - bubbleWidth - margin);

    final double top =
        (topLeft.dy - 88).clamp(margin, screenSize.height - 190.0);

    _overlayEntry = OverlayEntry(
      builder: (ctx) => Stack(
        children: [
          Positioned.fill(
            child: GestureDetector(
              behavior: HitTestBehavior.translucent,
              onTap: _removeOverlay,
            ),
          ),
          Positioned(
            left: left,
            top: top,
            width: bubbleWidth,
            child: Material(
              color: Colors.transparent,
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () {},
                child: Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: Colors.grey.shade900.withValues(alpha: 0.97),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: Colors.cyanAccent.withValues(alpha: 0.65),
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withValues(alpha: 0.55),
                        blurRadius: 14,
                        offset: const Offset(0, 6),
                      ),
                    ],
                  ),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          const Icon(Icons.auto_awesome,
                              size: 14, color: Colors.cyanAccent),
                          const SizedBox(width: 5),
                          const Expanded(
                            child: Text(
                              '✨ AI 命中理由',
                              style: TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.bold,
                                color: Colors.cyanAccent,
                              ),
                            ),
                          ),
                          if (widget.similarity.isNotEmpty)
                            Container(
                              padding: const EdgeInsets.symmetric(
                                  horizontal: 6, vertical: 2),
                              decoration: BoxDecoration(
                                color: Colors.cyan.withValues(alpha: 0.22),
                                borderRadius: BorderRadius.circular(6),
                              ),
                              child: Text(
                                widget.similarity,
                                style: const TextStyle(
                                  fontSize: 10,
                                  fontWeight: FontWeight.bold,
                                  color: Colors.cyanAccent,
                                ),
                              ),
                            ),
                        ],
                      ),
                      const SizedBox(height: 6),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxHeight: 150),
                        child: SingleChildScrollView(
                          child: Text(
                            widget.reason,
                            style: const TextStyle(
                              fontSize: 12,
                              height: 1.4,
                              color: Colors.white,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
    overlay.insert(_overlayEntry!);
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: _toggleBubble,
      onLongPress: _toggleBubble,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
        decoration: BoxDecoration(
          color: Colors.black.withValues(alpha: 0.78),
          borderRadius: BorderRadius.circular(10),
          border: Border.all(
            color: Colors.cyanAccent.withValues(alpha: 0.7),
            width: 0.9,
          ),
        ),
        child: const Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.lightbulb_outline, size: 11, color: Colors.cyanAccent),
            SizedBox(width: 3),
            Text(
              '理由',
              style: TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.bold,
                color: Colors.cyanAccent,
              ),
            ),
          ],
        ),
      ),
    );
  }
}