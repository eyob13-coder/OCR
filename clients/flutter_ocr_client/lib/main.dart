import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'models/pending_scan.dart';
import 'screens/scan_screen.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  
  await Hive.initFlutter();
  Hive.registerAdapter(PendingScanAdapter());
  
  runApp(
    const ProviderScope(
      child: OcrClientApp(),
    ),
  );
}

class OcrClientApp extends StatelessWidget {
  const OcrClientApp({Key? key}) : super(key: key);

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Gubae LMS Scanner',
      theme: ThemeData(
        primarySwatch: Colors.blueGrey,
        fontFamily: 'NotoSerifEthiopic',
      ),
      home: const ScanScreen(),
    );
  }
}
