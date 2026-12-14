# Embedder checkpoints (S12)

Downloaded 2026-12-14 from the official sources below. Binary files are git-ignored (see "gitignore" at the end).
Use as `python extract.py --embedder <path.onnx>` only for the rows marked "direct". Details and caveats: notes/baselines.md.

| Id | Model / training data | Local file (bytes) | sha256 | Official source |
|---|---|---|---|---|
| A | ArcFace R50 / WebFace600K (buffalo_l pack) | not copied: ~/.insightface/models/buffalo_l/w600k_r50.onnx (174383860) | 4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43 | insightface python package, buffalo_l.zip (github.com/deepinsight/insightface/releases v0.7) |
| A' | R50 / WebFace600K, model_zoo GDrive file (NOT the same weights as A) | A_arcface_r50_webface600k/webface_r50.onnx (174383860) | 72765763420f7a1b009227580dc094f1f622b25ea7ab3a2f2f66a0f488d8749b | github.com/deepinsight/insightface/blob/master/model_zoo/README.md, row WebFace600K, GDrive 1N0GL-8ehw_bz2eZQWz2b0A5XBdXdxZhg (downloaded as webface_r50.onnx) |
| B | ArcFace R50-PFC / WebFace600K | B_arcface_r50_webface600k_pfc/webface_r50_pfc.onnx (174383860) | de0941494edf843c5605758cc76b104f4871c2e83fd6051fd1c7d077d659cdac | same README, row WebFace600K_pfc, GDrive 11TASXssTnwLY1ZqKlRjsJiV-1nWu9pDY |
| C | ArcFace R100 / Glint360K | C_arcface_r100_glint360k/glint360k_r100.onnx (260665334) | 4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf | same README, table "various depth IResNet", row R100 Glint360K, GDrive 1Gh8C-bwl2B90RDrvKJkXafvZC3q4_H_z (file was named model.onnx) |
| D | ArcFace R100 / MS1MV3 | D_arcface_r100_ms1mv3/ms1mv3_r100.onnx (260665334) | e621347fb906a1a6f4121977c502ae5fb9f02ee418c9b94959c8ff95d469a602 | same table, row R100 MS1MV3, GDrive 1fZOfvfnavFYjzfFoKTh5j1YDcS8KCnio (named model.onnx) |
| E | AdaFace IR-101 / WebFace12M | E_adaface_ir101_webface12m/adaface_ir101_webface12m.ckpt (1526801999, Lightning ckpt incl. 617k-class head) | 0e7a3238d2a50f3fe3860782534928ac7cb2598977cf897f6869fd5ac2493fd0 | github.com/mk-minchul/AdaFace README "Pretrained Models", R100 WebFace12M, GDrive 1dswnavflETcnAuplZj1IOKKP0eM8ITgT |
| F | MagFace iResNet100 / MS1MV2 | F_magface_ir100_ms1mv2/magface_epoch_00025.pth (283040192) | cfeba792dada6f1f30d1e118aff077d493dd95dd76c77c30f57f90fd0164ad58 | github.com/IrvingMeng/MagFace README table, DDP MagFace iResNet100 MS1MV2, GDrive 1Bd87admxOZvbIOAyTkGEntsEz3fyMt7H |
| G | FaceNet Inception-ResNet-v1 / VGGFace2 (facenet-pytorch port of davidsandberg 20180402-114759) | G_facenet_vggface2/20180402-114759-vggface2.pt (111898327) | 281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b | github.com/timesler/facenet-pytorch/releases/tag/v2.2.9 |
| H | SFace (MobileFaceNet, SFace loss) 2021dec | H_sface/face_recognition_sface_2021dec.onnx (38696353) | 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 (= HF x-linked-etag) | github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface |
| I | ArcFace R100 / MS1MV2 (stand-in for Son et al. LResNet100E-IR@ms1m-refine-v2) | I_son_arcface_r100_ms1mv2/ms1mv2_r100.onnx (260995041) | ee9c67f6d6425c7f7380d4f32db037512979129dfd38bb80f9a92a3bf9396d27 | insightface model_zoo README, row R100 MS1MV2, GDrive 1772DTho9EG047KNUIv2lop2e7EobiCFn (named model.onnx) |
| Q | QCFace-Arc IR100 / MS1MV3 (head has 93431 classes) | QCFace_ir100/qcface_ir100.pth (904616769, state_dict + optimizer) | 0a1282f96bbb2b3ddffcab8efae77869c68fd9ccae56ea43ecc668946aa36333 | github.com/hpcc-hcmut/QCFace README, link "QCFace-Arc-IR100" (SharePoint lnd3-my.sharepoint.com, folder Public Model Weights/QCFace/IR100/qcface.pth; needs a cookie jar, plain curl gets 403) |
| Q-onnx | Derived by us from Q: backbone only, input = raw RGB 0-255 NCHW (Sub/Mul first so insightface sets mean 0, std 1), dynamic batch, opset 13 | QCFace_ir100/qcface_ir100_rgb255.onnx (260699883) | 7a29ab877acc035eee14af029276c8046c46f312fcbcfee42caed1c285b8a295 | produced by the scratch script described in notes/baselines.md (verified ORT vs torch, max abs diff 4e-5) |

Licences (as stated by the sources; check again before redistributing anything):
InsightFace models: non-commercial research only. AdaFace: free for non-commercial research (MSU licence for commercial use). MagFace code: Apache-2.0 (no separate statement for the weights). facenet-pytorch: MIT (weights ported from davidsandberg/facenet, MIT). OpenCV Zoo SFace: Apache-2.0 (training data not documented, opencv_zoo issue 313). QCFace code: MIT (no statement for the weights).

## gitignore

Already covered by .gitignore: *.onnx, *.pth, *.pt. Needs to be added: `*.ckpt` (E is a .ckpt and shows as untracked now). Optional safety line: `models/embedders/*/*` plus `!models/embedders/SOURCES.md` (SOURCES.md itself must stay trackable; it sits in models/embedders/, not in a subfolder, so the pattern `models/embedders/*/` is enough).
