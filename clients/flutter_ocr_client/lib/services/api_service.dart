import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;
import '../models/ocr_response.dart';

class ApiService {
  static const String _baseUrl = 'http://10.0.2.2:8000'; // Default Android emulator localhost

  Future<OCRResponse> processImage(File imageFile) async {
    final uri = Uri.parse('$_baseUrl/ocr/process?include_sync_manifest=true');
    
    final request = http.MultipartRequest('POST', uri)
      ..fields['source_type'] = 'manuscript'
      ..fields['requested_output'] = 'text_with_boxes'
      ..files.add(await http.MultipartFile.fromPath('file', imageFile.path));

    final response = await request.send().timeout(const Duration(seconds: 30));
    
    if (response.statusCode == 200) {
      final responseBody = await response.stream.bytesToString();
      final json = jsonDecode(responseBody);
      return OCRResponse.fromJson(json);
    } else {
      throw Exception('Failed to upload image. Status code: ${response.statusCode}');
    }
  }
}
