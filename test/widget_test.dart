import 'package:flutter_test/flutter_test.dart';
import 'package:meme_cilpbroad/main.dart';

void main() {
  testWidgets('App smoke test', (WidgetTester tester) async {
    await tester.pumpWidget(const MemeClipboardApp());
    expect(find.text('⚡ 聯網梗圖剪貼簿'), findsOneWidget);
  });
}