# Cat Pose Model Estimator For A Camera Guided Laser Toy
This is the trained model for a toy that will consist of a camera, a laser pointer, and a rotation device to move it around. As of right now, model finds keypoints in images of the cat.
Those points will then be used to predict where the cat is looking to calculate the optimal placement of the laser pointer to keep the cat engaged.
Training images are all hand labelled points. 

<p align="center">
  <img src="results/trained_snapshots.png" alt="Training images with my hand-labelled keypoints" width="480">
</p>


## Results
Measured on a held out session that the model never saw during training, the share of keypoints that landed within 10% of the cat's body size from the keypoints that I manually labelled is as follows:

| Keypoint | Model | Baseline | Model median error | Baseline median error |
|---|---|---|---|---|
| Right ear | **82%** | 0% | 6.1% | 38.1% |
| Neck | **78%** | 5% | 5.9% | 26.3% |
| Left ear | **74%** | 3% | 6.9% | 35.0% |
| Nose | **71%** | 3% | 7.2% | 33.3% |
| Tail | **57%** | 9% | 8.4% | 22.7% |
| Left front paw | **39%** | 13% | 12.4% | 25.0% |
| Right front paw | **37%** | 5% | 12.5% | 29.4% |
| **All** | **63%** | **5%** | **7.7%** | **30.4%** |

**YOLO pose metrics:**
 
| Split | Frames | Pose mAP50 | Pose mAP50-95 |
|---|---|---|---|
| Test (session 3) | 99 | 0.97 | 0.64 |
| Validation (end of session 2) | 24 | 0.81 | 0.43 |

In the pretrained detector used as the baseline, YOLO11n found the cat in 62% of sampled frames accidentally mislabeling the cat as a dog in 29% of those. It also completely missed the cat once.

## Limitations
The front paws are a weak point because they are always tucked away under the cat or have so much motion blur that it is impossible to find a good single place to identify as being a "paw", this should be fixed when the camera that will be actually used on the finished product arrives since it will have better motion capture than a phone.

## AI Disclosure
Part of this code was proofread with AI, which provided many suggestions, of which several were accepted.