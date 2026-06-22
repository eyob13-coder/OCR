import 'package:hive/hive.dart';

part 'pending_scan.g.dart';

@HiveType(typeId: 0)
class PendingScan extends HiveObject {
  @HiveField(0)
  final String id;

  @HiveField(1)
  final String imagePath;

  @HiveField(2)
  final DateTime capturedAt;

  @HiveField(3)
  int retryCount;

  PendingScan({
    required this.id,
    required this.imagePath,
    required this.capturedAt,
    this.retryCount = 0,
  });
}
