import 'dart:async';
import 'dart:typed_data';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';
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
      title: 'Edge Object Detector',
      theme: ThemeData(useMaterial3: true, colorSchemeSeed: Colors.blue),
      home: const CameraObjectDetectionScreen(),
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

  // New UI / state
  int _selectedCameraIndex = 0;
  bool _torchEnabled = false;
  double _detectionThreshold = 0.3; // 0.0 - 1.0
  int _inferenceMs = 0;
  double _fps = 0.0;
  int _framesSinceLast = 0;
  DateTime _lastFpsTime = DateTime.now();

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

    // Prefer back camera if available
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
      imageFormatGroup: ImageFormatGroup.yuv420,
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
    } catch (_) {
      // ignore
    }
  }

  Future<void> _capturePicture() async {
    if (_controller == null || !_controller!.value.isInitialized) return;
    try {
      final file = await _controller!.takePicture();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Captured: ${file.path}')));
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Capture failed: $e')));
    }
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

      final detectStart = DateTime.now();
      final objects = await _objectDetector.processImage(inputImage);
      final detectMs = DateTime.now().difference(detectStart).inMilliseconds;

      // Debug logging to help verify detections on-device
      if (objects.isNotEmpty) {
        print('DETECT: ${objects.length} object(s) detected');
        for (final o in objects) {
          final labels = o.labels.map((l) => '${l.text}:${(l.confidence * 100).toStringAsFixed(0)}%').join(', ');
          print('  bbox=${o.boundingBox} labels=[$labels]');
        }
      }

      final now = DateTime.now();
      _framesSinceLast++;
      final elapsed = now.difference(_lastFpsTime).inMilliseconds;
      if (elapsed >= 1000) {
        _fps = (_framesSinceLast * 1000) / (elapsed);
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
      // ignore frame errors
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
      appBar: AppBar(title: const Text('Edge Object Detector'), actions: [
        IconButton(
          tooltip: 'Open YOLO detector',
          icon: const Icon(Icons.bolt),
          onPressed: () {
            Navigator.of(context).push(MaterialPageRoute(builder: (_) => const YOLODetection()));
          },
        )
      ]),
      body: _controller == null || !_controller!.value.isInitialized
          ? const Center(child: CircularProgressIndicator())
          : Stack(
              fit: StackFit.expand,
              children: [
                CameraPreview(_controller!),
                if (_imageSize != null)
                  CustomPaint(
                    painter: ObjectDetectorPainter(_objects, _imageSize!, _controller!, _detectionThreshold),
                  ),

                // Top-left info panel
                Positioned(
                  left: 8,
                  top: 8,
                  child: Container(
                    padding: const EdgeInsets.all(6),
                    decoration: BoxDecoration(color: Colors.black45, borderRadius: BorderRadius.circular(6)),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Cam: ${_controller!.description.lensDirection.name}', style: const TextStyle(color: Colors.white, fontSize: 12)),
                        Text('FPS: ${_fps.toStringAsFixed(1)}', style: const TextStyle(color: Colors.white, fontSize: 12)),
                        Text('Infer: $_inferenceMs ms', style: const TextStyle(color: Colors.white, fontSize: 12)),
                        Text('Objects: ${_objects.length}', style: const TextStyle(color: Colors.white, fontSize: 12)),
                      ],
                    ),
                  ),
                ),

                // Top-right controls
                Positioned(
                  right: 8,
                  top: 8,
                  child: Column(
                    children: [
                      FloatingActionButton.small(
                        heroTag: 'switch',
                        onPressed: _switchCamera,
                        child: const Icon(Icons.cameraswitch),
                      ),
                      const SizedBox(height: 8),
                      FloatingActionButton.small(
                        heroTag: 'flash',
                        onPressed: _toggleFlash,
                        backgroundColor: _torchEnabled ? Colors.amber : null,
                        child: const Icon(Icons.flash_on),
                      ),
                      const SizedBox(height: 8),
                      FloatingActionButton.small(
                        heroTag: 'capture',
                        onPressed: _capturePicture,
                        child: const Icon(Icons.camera_alt),
                      ),
                    ],
                  ),
                ),

                // Bottom threshold slider
                Positioned(
                  left: 16,
                  right: 16,
                  bottom: 24,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                        decoration: BoxDecoration(color: Colors.black45, borderRadius: BorderRadius.circular(8)),
                        child: Row(
                          children: [
                            const Icon(Icons.filter_alt, color: Colors.white, size: 18),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Slider(
                                value: _detectionThreshold,
                                min: 0.0,
                                max: 1.0,
                                divisions: 20,
                                label: '${(_detectionThreshold * 100).toStringAsFixed(0)}%',
                                onChanged: (v) => setState(() => _detectionThreshold = v),
                              ),
                            ),
                            Text('${(_detectionThreshold * 100).toStringAsFixed(0)}%', style: const TextStyle(color: Colors.white)),
                          ],
                        ),
                      ),
                    ],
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
    final paint = Paint()..style = PaintingStyle.stroke..strokeWidth = 2.0..color = Colors.red;
    final textStyle = TextStyle(color: Colors.yellow, fontSize: 14, backgroundColor: Colors.black54);

    // Improved mapping: use the camera preview size when available.
    // The CameraPreview typically scales the preview to cover the widget
    // (cropping one axis). We compute a cover-fit transform so boxes
    // map correctly to the visible preview area.
    final preview = controller.value.previewSize ?? imageSize;
    double previewW = preview.width;
    double previewH = preview.height;

    // If preview orientation differs from widget orientation, swap dims.
    final bool widgetIsPortrait = size.height > size.width;
    final bool previewIsPortrait = previewH > previewW;
    if (widgetIsPortrait != previewIsPortrait) {
      final tmp = previewW;
      previewW = previewH;
      previewH = tmp;
    }

    // Use cover scale (same as BoxFit.cover used by CameraPreview)
    final double scale = math.max(size.width / previewW, size.height / previewH);
    final double scaledPreviewW = previewW * scale;
    final double scaledPreviewH = previewH * scale;
    final double dx = (scaledPreviewW - size.width) / 2;
    final double dy = (scaledPreviewH - size.height) / 2;
    final bool isFront = controller.description.lensDirection == CameraLensDirection.front;

    for (final obj in objects) {
      final rect = obj.boundingBox;

      // map from image coordinates to scaled preview coordinates
      double left = rect.left * scale - dx;
      double top = rect.top * scale - dy;
      double right = rect.right * scale - dx;
      double bottom = rect.bottom * scale - dy;

      // Mirror horizontally for front camera preview
      if (isFront) {
        final l = left;
        final r = right;
        left = size.width - r;
        right = size.width - l;
      }

      // Clamp to widget bounds (avoid drawing outside canvas)
      left = left.clamp(0.0, size.width);
      right = right.clamp(0.0, size.width);
      top = top.clamp(0.0, size.height);
      bottom = bottom.clamp(0.0, size.height);

      final r = Rect.fromLTRB(left, top, right, bottom);

      // Color by label confidence (if available)
      Color boxColor = Colors.red;
      double conf = 0.0;
      if (obj.labels.isNotEmpty) {
        conf = obj.labels.first.confidence;
      }
      if (conf >= 0.75) {
        boxColor = Colors.green;
      } else if (conf >= 0.5) {
        boxColor = Colors.orange;
      }

      final boxPaint = paint..color = boxColor;
      canvas.drawRect(r, boxPaint);

      String labelText = '';
      if (obj.labels.isNotEmpty && obj.labels.first.confidence >= threshold) {
        final label = obj.labels.first;
        labelText = '${label.text} ${(label.confidence * 100).toStringAsFixed(0)}%';
      }

      if (labelText.isNotEmpty) {
        final textSpan = TextSpan(text: labelText, style: textStyle);
        final tp = TextPainter(text: textSpan, textDirection: TextDirection.ltr);
        tp.layout(minWidth: 0, maxWidth: size.width);
        tp.paint(canvas, Offset(left, top - tp.height - 2));
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}

// --- YOLO screen using ultralytics_yolo package ---
class YOLODetection extends StatefulWidget {
  const YOLODetection({super.key});

  @override
  State<YOLODetection> createState() => _YOLODetectionState();
}

class _YOLODetectionState extends State<YOLODetection> {
  List<YOLOResult> _detections = [];
  double _fps = 0;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('${_detections.length} objects'),
        backgroundColor: Colors.black54,
        actions: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Center(child: Text('${_fps.toStringAsFixed(1)} FPS', style: const TextStyle(color: Colors.greenAccent))),
          )
        ],
      ),
      body: YOLOView(
        modelPath: 'assets/models/yolo11n_int8.tflite',
        confidenceThreshold: 0.5,
        iouThreshold: 0.45,
        lensFacing: LensFacing.back,
        showOverlays: true,
        onResult: (results) {
          setState(() => _detections = results);
        },
        onPerformanceMetrics: (metrics) {
          setState(() => _fps = metrics.fps);
        },
      ),
    );
  }
}
