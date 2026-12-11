VisA Product Inspection Demo - standalone build
================================================

This folder is a self-contained build of the browser demo in demo/ of
https://github.com/faer1max/ComputerVison_project2

It needs no Python, no package installation and no VisA download. The
TorchScript encoder, the six product reference banks, the example images and
the web page are all inside this folder. All inference runs locally on the CPU;
the app does not contact the network.

Run it
------

Windows (10/11, 64-bit)
  Extract the whole zip, open the VisA-Inspector folder and double-click
  VisA-Inspector.exe. A console window appears and the inspection page opens in
  your default browser. Close the console window to stop the demo.
  If Windows SmartScreen appears, choose "More info" then "Run anyway".

macOS (Apple Silicon: M1/M2/M3/M4)
  Extract the zip, then right-click "Run VisA Inspector.command" and choose
  Open. If Gatekeeper still blocks it, open Terminal, drag the
  VisA-Inspector folder into the window, and run:
      cd path/to/VisA-Inspector && ./VisA-Inspector
  You can also run ./VisA-Inspector directly from Terminal. Keep the Terminal
  window open while using the demo and press Control-C to stop.

Linux (x86-64, glibc 2.35 or newer)
  Extract the zip and run:
      cd VisA-Inspector
      chmod +x VisA-Inspector
      ./VisA-Inspector
  Press Control-C to stop.

The page is served at http://127.0.0.1:8765/ and should open automatically.
If the port is busy, the app uses the next free port and prints the URL in the
console. Pass --port 9000 (or another port) to choose a starting port, and
--no-browser to suppress the automatic browser window.

Using the demo
--------------

Choose "Browse examples" to load a normal or anomalous sample for one of the
six VisA products, or "Upload my image" to inspect a JPEG/PNG (up to 16 MiB and
25 megapixels) and select the product shown in the photo. Press "Inspect image".
The panel shows the input, the continuous anomaly heatmap and the binary defect
mask; the JSON score, threshold and OK/NG decision appear above it. "Save panel"
downloads the displayed result.

The six supported products are candle, capsules, cashew, chewinggum, fryum and
pipe_fryum. The detector is a cross-product fine-tuned DINOv2 ViT-S/14 with
two-shot nearest-neighbor patch matching and an 8x compressed reference bank.
The threshold for each product comes from its 20 reserved normal calibration
images; it is fixed in assets/d8/calibration.json.

Notes
-----

The executables are unsigned. Windows SmartScreen and macOS Gatekeeper may warn
about an unidentified developer; use the per-platform instructions above. The
macOS build is arm64 only because the pinned PyTorch release no longer ships an
Intel macOS wheel.

Reported example scores (CPU, rounded): candle sample-a (normal) 0.067689 with
threshold 0.190127 -> OK; candle sample-b (anomalous) 0.349979 -> NG.

Model: DINOv2 (Meta Platforms, Apache-2.0) fine-tuned by the project; foreground
masking and map construction follow AnomalyDINO. The bundled licenses are in
assets/d8/LICENSE-DINOv2.txt and assets/d8/LICENSE-AnomalyDINO.txt. Sample
images and derived panels are from VisA (Yang Zou et al., ECCV 2022, CC BY 4.0;
https://github.com/amazon-science/spot-diff).

Source and build recipe:
https://github.com/faer1max/ComputerVison_project2/tree/main/demo
https://github.com/faer1max/ComputerVison_project2/tree/main/packaging
