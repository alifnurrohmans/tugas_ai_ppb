import 'dart:async';
import 'dart:io'; // Tambahan untuk deteksi OS (Android/iOS)
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart'; // Tambahan untuk WriteBuffer
import 'package:flutter/material.dart';
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';
import 'package:permission_handler/permission_handler.dart';

late final List<CameraDescription> cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Object Detection',
      theme: ThemeData.dark(useMaterial3: true),
      home: const YOLODetectionScreen(),
    );
  }
}

class YOLODetectionScreen extends StatefulWidget {
  const YOLODetectionScreen({super.key});

  @override
  State<YOLODetectionScreen> createState() => _YOLODetectionScreenState();
}

class _YOLODetectionScreenState extends State<YOLODetectionScreen> {
  CameraController? _controller;
  late final ObjectDetector _objectDetector;
  bool _isDetecting = false;
  List<DetectedObject> _objects = [];
  Size? _imageSize;

  double _fps = 0.0;
  int _framesSinceLast = 0;
  DateTime _lastFpsTime = DateTime.now();
  int _inferenceMs = 0;
  double _confidenceThreshold = 0.3;
  int _selectedCameraIndex = 0;
  bool _torchEnabled = false;

  @override
  void initState() {
    super.initState();
    final options = ObjectDetectorOptions(
      mode: DetectionMode.stream,
      classifyObjects: true,
      multipleObjects: true,
    );
    _objectDetector = ObjectDetector(options: options);
    _initialize();
  }

  Future<void> _initialize() async {
    final status = await Permission.camera.request();
    if (!status.isGranted) return;

    final backIndex = cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.back);
    _selectedCameraIndex = backIndex >= 0 ? backIndex : 0;

    await _startCamera(_selectedCameraIndex);
  }

  Future<void> _startCamera(int cameraIndex) async {
    try {
      await _controller?.stopImageStream();
      await _controller?.dispose();
    } catch (_) {}

    final camera = cameras[cameraIndex];
    _controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      // PERBAIKAN: Gunakan format yang spesifik untuk OS agar ML Kit bisa baca
      imageFormatGroup: Platform.isAndroid ? ImageFormatGroup.nv21 : ImageFormatGroup.bgra8888,
    );

    await _controller!.initialize();
    if (!mounted) return;
    setState(() {});

    await _controller!.startImageStream(_processCameraImage);
  }

  Future<void> _switchCamera() async {
    if (cameras.length < 2) return;
    _selectedCameraIndex = (_selectedCameraIndex + 1) % cameras.length;
    await _startCamera(_selectedCameraIndex);
  }

  Future<void> _toggleFlash() async {
    if (_controller == null) return;
    try {
      _torchEnabled = !_torchEnabled;
      await _controller!.setFlashMode(_torchEnabled ? FlashMode.torch : FlashMode.off);
      setState(() {});
    } catch (_) {}
  }

  void _processCameraImage(CameraImage image) async {
    if (_isDetecting) return;
    _isDetecting = true;

    try {
      // PERBAIKAN: Cara extract byte gambar yang aman untuk ML Kit menggunakan WriteBuffer
      final WriteBuffer allBytes = WriteBuffer();
      for (final Plane plane in image.planes) {
        allBytes.putUint8List(plane.bytes);
      }
      final bytes = allBytes.done().buffer.asUint8List();

      final Size imageSize = Size(image.width.toDouble(), image.height.toDouble());
      _imageSize = imageSize;

      final cameraDesc = _controller!.description;
      final rotation = InputImageRotationValue.fromRawValue(cameraDesc.sensorOrientation) ?? InputImageRotation.rotation0deg;
      
      // Deteksi format otomatis
      final format = InputImageFormatValue.fromRawValue(image.format.raw) ?? 
          (Platform.isAndroid ? InputImageFormat.nv21 : InputImageFormat.bgra8888);

      final metadata = InputImageMetadata(
        size: imageSize,
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      );

      final inputImage = InputImage.fromBytes(bytes: bytes, metadata: metadata);

      final detectStart = DateTime.now();
      final objects = await _objectDetector.processImage(inputImage);
      final detectMs = DateTime.now().difference(detectStart).inMilliseconds;

      final now = DateTime.now();
      _framesSinceLast++;
      final elapsed = now.difference(_lastFpsTime).inMilliseconds;
      if (elapsed >= 1000) {
        _fps = (_framesSinceLast * 1000) / elapsed;
        _framesSinceLast = 0;
        _lastFpsTime = now;
      }

      if (mounted) {
        setState(() {
          _objects = objects;
          _inferenceMs = detectMs;
        });
      }
    } catch (e) {
      // Tampilkan error di console jika gagal
      debugPrint('🔥 ERROR DETEKSI ML KIT: $e');
    } finally {
      _isDetecting = false;
    }
  }

  @override
  void dispose() {
    _controller?.dispose();
    _objectDetector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Object Detection'),
        backgroundColor: Colors.black54,
        elevation: 0,
        actions: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Center(
              child: Text(
                '${_fps.toStringAsFixed(1)} FPS',
                style: const TextStyle(color: Colors.greenAccent, fontSize: 16, fontWeight: FontWeight.bold),
              ),
            ),
          ),
        ],
      ),
      body: _controller == null || !_controller!.value.isInitialized
          ? const Center(child: CircularProgressIndicator())
          : Stack(
              fit: StackFit.expand,
              children: [
                CameraPreview(_controller!),
                if (_imageSize != null)
                  Positioned.fill(
                    child: CustomPaint(
                      painter: ObjectDetectorPainter(_objects, _imageSize!, _controller!, _confidenceThreshold),
                    ),
                  ),
                Positioned(
                  left: 12,
                  top: 12,
                  child: Container(
                    padding: const EdgeInsets.all(10),
                    decoration: BoxDecoration(
                      color: Colors.black87,
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Camera: ${_controller!.description.lensDirection.name}',
                          style: const TextStyle(color: Colors.white, fontSize: 13, fontWeight: FontWeight.bold),
                        ),
                        Text(
                          'Objects: ${_objects.length}',
                          style: const TextStyle(color: Colors.greenAccent, fontSize: 13, fontWeight: FontWeight.bold),
                        ),
                        Text(
                          'Infer: ${_inferenceMs}ms',
                          style: const TextStyle(color: Colors.yellow, fontSize: 12),
                        ),
                      ],
                    ),
                  ),
                ),
                Positioned(
                  right: 12,
                  top: 12,
                  child: Column(
                    children: [
                      FloatingActionButton.small(
                        heroTag: 'switch_camera',
                        onPressed: _switchCamera,
                        backgroundColor: Colors.blue.shade700,
                        child: const Icon(Icons.cameraswitch),
                      ),
                      const SizedBox(height: 8),
                      FloatingActionButton.small(
                        heroTag: 'torch',
                        onPressed: _toggleFlash,
                        backgroundColor: _torchEnabled ? Colors.amber : Colors.blue.shade700,
                        child: const Icon(Icons.flash_on),
                      ),
                    ],
                  ),
                ),
                Positioned(
                  left: 16,
                  right: 16,
                  bottom: 20,
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                    decoration: BoxDecoration(
                      color: Colors.black87,
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: Row(
                      children: [
                        const Icon(Icons.filter_alt, color: Colors.yellowAccent, size: 20),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Slider(
                            value: _confidenceThreshold,
                            min: 0.0,
                            max: 1.0,
                            divisions: 20,
                            label: '${(_confidenceThreshold * 100).toStringAsFixed(0)}%',
                            onChanged: (value) {
                              setState(() => _confidenceThreshold = value);
                            },
                          ),
                        ),
                        const SizedBox(width: 8),
                        Text(
                          '${(_confidenceThreshold * 100).toStringAsFixed(0)}%',
                          style: const TextStyle(color: Colors.white, fontWeight: FontWeight.bold),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
    );
  }
}

class ObjectDetectorPainter extends CustomPainter {
  final List<DetectedObject> objects;
  final Size imageSize;
  final CameraController controller;
  final double threshold;

  ObjectDetectorPainter(this.objects, this.imageSize, this.controller, this.threshold);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..style = PaintingStyle.stroke..strokeWidth = 3.0;
    final textStyle = const TextStyle(
      color: Colors.white,
      fontSize: 16,
      fontWeight: FontWeight.bold,
      backgroundColor: Colors.black87,
    );

    final preview = controller.value.previewSize ?? imageSize;
    double previewW = preview.width;
    double previewH = preview.height;

    final bool widgetIsPortrait = size.height > size.width;
    final bool previewIsPortrait = previewH > previewW;
    if (widgetIsPortrait != previewIsPortrait) {
      final tmp = previewW;
      previewW = previewH;
      previewH = tmp;
    }

    final double scale = math.max(size.width / previewW, size.height / previewH);
    final double scaledPreviewW = previewW * scale;
    final double scaledPreviewH = previewH * scale;
    final double dx = (scaledPreviewW - size.width) / 2;
    final double dy = (scaledPreviewH - size.height) / 2;
    final bool isFront = controller.description.lensDirection == CameraLensDirection.front;

    for (final obj in objects) {
      final rect = obj.boundingBox;

      double left = rect.left * scale - dx;
      double top = rect.top * scale - dy;
      double right = rect.right * scale - dx;
      double bottom = rect.bottom * scale - dy;

      if (isFront) {
        final l = left;
        final r = right;
        left = size.width - r;
        right = size.width - l;
      }

      left = left.clamp(0.0, size.width);
      right = right.clamp(0.0, size.width);
      top = top.clamp(0.0, size.height);
      bottom = bottom.clamp(0.0, size.height);

      final r = Rect.fromLTRB(left, top, right, bottom);

      Color boxColor = Colors.red;
      double conf = 0.0;
      if (obj.labels.isNotEmpty) {
        conf = obj.labels.first.confidence;
      }
      
      // Jika confidence di bawah batas (slider UI), jangan digambar
      if (conf > 0 && conf < threshold) continue;

      if (conf >= 0.75) {
        boxColor = Colors.green;
      } else if (conf >= 0.5) {
        boxColor = Colors.yellow;
      } else if (conf >= 0.3) {
        boxColor = Colors.orange;
      }

      final boxPaint = paint..color = boxColor;
      canvas.drawRect(r, boxPaint);

      final bgPaint = Paint()..color = boxColor.withAlpha(80);
      canvas.drawRect(r, bgPaint);

      String labelText = '';
      if (obj.labels.isNotEmpty && obj.labels.first.confidence >= threshold) {
        final label = obj.labels.first;
        labelText = '${label.text} ${(label.confidence * 100).toStringAsFixed(0)}%';
      }

      if (labelText.isNotEmpty) {
        final textSpan = TextSpan(text: labelText, style: textStyle);
        final textPainter = TextPainter(text: textSpan, textDirection: TextDirection.ltr);
        textPainter.layout(minWidth: 0, maxWidth: size.width);
        textPainter.paint(canvas, Offset(left + 2, top - textPainter.height - 2));
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}