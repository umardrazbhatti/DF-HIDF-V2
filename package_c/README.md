# Package C · E14 and E15

These workers extend the read-only Package B deletion routines. Private launchers supply frozen assignments and verified inputs. No video, model checkpoint, study key, credentials or experimental output belongs in this repository.

- E14 uses an ellipse comparator plus landmark-centred mouth and eye regions, an irregular boundary, two disconnected regions and a moving region. The same time-averaged 7 × 7 coverage drives one fixed pixel ordering over the frames. Each worker saves packed per-frame masks, predictions, input-gradient localization, the centre prior and paired deletion curves for eligible detections.
- E15 evaluates the two public GenD checkpoints independently. See the [original implementation](https://github.com/yermandy/GenD), [CLIP release](https://huggingface.co/yermandy/GenD_CLIP_L_14) and [DINOv3 release](https://huggingface.co/yermandy/GenD_DINOv3_L). Both share one training method. The adapter strictly loads the vision encoder and normalized linear head from the authors’ safetensors. CLIP uses the pooled representation before projection. DINOv3 uses the class token. Average 16 frame-level fake probabilities for compatibility with this study. Test the reference subset before any localization run. Observe the upstream terms on models and data.

A job uses two isolated GPU workers. The pilot scores both sides and repeats the mask ordering. Pilot scores stay separate from production. Only a matching partial checkpoint may resume. Coverage and detection counts include unsuccessful detections. Interpret mask tests as localization controls. Preserve missing landmarks, failed compatibility checks and exclusions.

Run `python -I -B package_c/test_protocol.py` for offline contract tests. These do not establish GPU compatibility. Detector execution, calibration checks, mask replay and hardware requirements are tested in the private runtime.
