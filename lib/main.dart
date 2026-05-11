import 'dart:async';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';
import 'package:permission_handler/permission_handler.dart';

late final List<CameraDescription> cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Edge Object Detector',
      theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.blue),
      home: CameraObjectDetectionScreen(),
    );
  }
}

class CameraObjectDetectionScreen extends StatefulWidget {
  const CameraObjectDetectionScreen({super.key});

  @override
  State<CameraObjectDetectionScreen> createState() => _CameraObjectDetectionScreenState();
}

class _CameraObjectDetectionScreenState extends State<CameraObjectDetectionScreen> {
  CameraController? _controller;
  late final ObjectDetector _objectDetector;
  bool _isDetecting = false;
  List<DetectedObject> _objects = [];
  Size? _imageSize;

  @override
  void initState() {
    super.initState();
    _initialize();
    final options = ObjectDetectorOptions(
      mode: DetectionMode.stream,
      classifyObjects: true,
      multipleObjects: true,
    );
    _objectDetector = ObjectDetector(options: options);
  }

  Future<void> _initialize() async {
    final status = await Permission.camera.request();
    if (!status.isGranted) return;

    final camera = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );

    _controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    await _controller!.initialize();
    if (!mounted) return;
    setState(() {});

    await _controller!.startImageStream(_processCameraImage);
  }

  void _processCameraImage(CameraImage image) async {
    if (_isDetecting) return;
    _isDetecting = true;

    try {
      final totalBytes = image.planes.fold<int>(0, (sum, p) => sum + p.bytes.length);
      final bytes = Uint8List(totalBytes);
      var offset = 0;
      for (final Plane plane in image.planes) {
        bytes.setRange(offset, offset + plane.bytes.length, plane.bytes);
        offset += plane.bytes.length;
      }

      final Size imageSize = Size(image.width.toDouble(), image.height.toDouble());
      _imageSize = imageSize;

      final cameraDesc = _controller!.description;
      final rotation = InputImageRotationValue.fromRawValue(cameraDesc.sensorOrientation) ?? InputImageRotation.rotation0deg;
      final format = InputImageFormatValue.fromRawValue(image.format.raw) ?? InputImageFormat.yuv_420_888;

      final metadata = InputImageMetadata(
        size: imageSize,
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.isNotEmpty ? image.planes[0].bytesPerRow : image.width,
      );

      final inputImage = InputImage.fromBytes(bytes: bytes, metadata: metadata);

      final objects = await _objectDetector.processImage(inputImage);

      if (mounted) {
        setState(() {
          _objects = objects;
        });
      }
    } catch (e) {
      // ignore errors from frames
      // print('Detection error: $e');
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
      appBar: AppBar(title: const Text('Edge Object Detector')),
      body: _controller == null || !_controller!.value.isInitialized
          ? const Center(child: CircularProgressIndicator())
          : Stack(
              fit: StackFit.expand,
              children: [
                CameraPreview(_controller!),
                if (_imageSize != null)
                  CustomPaint(
                    painter: ObjectDetectorPainter(_objects, _imageSize!, _controller!),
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

  ObjectDetectorPainter(this.objects, this.imageSize, this.controller);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..style = PaintingStyle.stroke..strokeWidth = 2.0..color = Colors.red;
    final textStyle = TextStyle(color: Colors.yellow, fontSize: 14, backgroundColor: Colors.black54);

    // The camera preview and image have different orientations and sizes.
    // This mapping uses a simple scale. Depending on device orientation
    // you may need to swap width/height or apply transforms.
    final double scaleX = size.width / imageSize.height;
    final double scaleY = size.height / imageSize.width;

    for (final obj in objects) {
      final rect = obj.boundingBox;
      final left = rect.left * scaleX;
      final top = rect.top * scaleY;
      final right = rect.right * scaleX;
      final bottom = rect.bottom * scaleY;

      final r = Rect.fromLTRB(left, top, right, bottom);
      canvas.drawRect(r, paint);

      final label = obj.labels.isNotEmpty ? '${obj.labels.first.text} ${(obj.labels.first.confidence * 100).toStringAsFixed(0)}%' : 'Object';
      final textSpan = TextSpan(text: label, style: textStyle);
      final tp = TextPainter(text: textSpan, textDirection: TextDirection.ltr);
      tp.layout(minWidth: 0, maxWidth: size.width);
      tp.paint(canvas, Offset(left, top - tp.height - 2));
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
