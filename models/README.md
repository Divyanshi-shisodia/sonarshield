# models/

Place your trained YOLO-Seg checkpoint here as:

```
models/sonar_model.pt
```

If this file is not present (or the `ultralytics` package is not
installed), SONARSHIELD automatically runs in **Demonstration / Sample
Inference** mode using a transparent classical computer-vision detector
instead. The UI always clearly labels which mode is active — demo
detections are never presented as the trained model's output.

See the main `README.md` at the project root, section "Training your own
model", for the end-to-end steps to get a `sonar_model.pt` here.
