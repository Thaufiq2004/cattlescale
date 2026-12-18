# �� CattleScale

**Estimate a cow's body weight from a few photos. No scale, no code.**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cattlescale-q8ach7snj6psxuvmhxbhma.streamlit.app)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

CattleScale takes 1 to 4 photos of an animal (optionally plus its height) and returns an
estimated live weight in kg, together with the typical error of the model. It is built for
farmers, cattle traders, students and researchers who do not have a weighing scale nearby.

> ⚠️ **Estimates only.** Not a replacement for a scale. Do not use it alone for medicine
> dosing or financial decisions.

---

## 🚀 Use it (no coding)

**Option 1: Web app.** Open the [hosted app](https://cattlescale-q8ach7snj6psxuvmhxbhma.streamlit.app), upload photos,
click **Estimate weight**.

**Option 2: Run on your own computer.** Install [Python 3.10+](https://www.python.org/downloads/),
download this repository (green **Code** button, then **Download ZIP**), unzip, then:

| System | Do this |
|---|---|
| Windows | Double-click `run_app.bat` |
| Mac / Linux | Open a terminal in the folder and run `bash run_app.command` |

The first start installs everything (a few minutes). Your browser opens the app automatically.

## 📸 How to use the app

1. **Upload 1 to 4 photos of the same animal.** The whole body must be visible, standing on
   flat ground, in daylight, from a few metres away. Keep other animals and people out of frame.
2. **Pick a mode.**
   - *Photos + height* (more accurate): enter the height at the shoulder. Age, teeth, sex,
     colour and breed are optional; leave them as "Not sure" if unknown.
   - *Photos only*: no extra information needed, but less accurate.
3. **Click "Estimate weight".** You get the weight in kg and lb and the typical error. Green boxes
   show which animal the model analysed.

## 📊 Accuracy

Evaluated with 5-fold cross-validation where every animal is predicted while **unseen** (no cow
appears in both training and test data).

| Mode | Mean absolute error | R² |
|---|---|---|
| Photos only | ≈ 24.9 kg | 0.63 |
| Photos + height and details | **≈ 19.4 kg** | **0.83** |

Height is the single most useful extra input. Errors are larger for very heavy or very light
animals. These numbers describe the training population, not every herd.

## ⚠️ Limitations

- Trained on **513 animals**: 507 bulls and 6 heifers, aged about 2 to 3 years, weighing
  150 to 816 kg, mostly local breeds from Bangladesh. Expect lower accuracy for dairy cows,
  calves, other breeds and other regions.
- Photo quality matters: partial bodies, heavy shadows, crowded scenes or extreme angles hurt accuracy.
- The model estimates weight; it does not measure health.

## 🧪 Body Condition Score (BCS): under construction

BCS estimation and BCS-based feed recommendations are **not part of the current release**.
They need a dataset of photos scored by experts, which is not yet available. The files
`src/feed_recommendation.py` and the BCS options in `config.yaml` are early experiments only.
Contributions and BCS-labelled data are welcome.

## 🔧 How it works

~~~
photos -> YOLOv8n finds the cow -> ResNet50 turns the cow crop into 2048 numbers
       -> average over all photos of the animal (+ body-box shape)
       -> PCA (32 dims) + optional height/age/teeth/sex/colour/breed
       -> ridge regression on log(weight) -> estimated kg
~~~

Detection uses a pretrained YOLOv8n (COCO "cow" class). Features come from a pretrained
ResNet50. Only the final ridge regression is trained on CID.

## 📁 Project structure

~~~
app.py                      the Streamlit web app (the no-code interface)
src/cattlescale_infer.py    photo -> features -> weight
src/detect.py               YOLOv8n cow detection
scripts/train_final.py      trains and exports the two models
scripts/run_pipeline.py     builds the feature table (extracts embeddings)
models/                     exported models + model_card.json
run_app.bat / run_app.command   one-click launchers
~~~

Other files (`src/train.py`, `src/predict.py`, `src/segment.py`, `src/features.py`,
`scripts/train_v2.py`, `scripts/calibrate_camera.py`) are earlier experiments, kept for reference.

## 🔁 Reproduce the training

1. Download the CID dataset (see below). Put the images in `data/raw/`, the metadata in
   `data/raw_cid.csv`, and create `data/labels.csv` (`image_filename,weight_kg`).
2. Build the feature table: `python3 scripts/run_pipeline.py train`
3. Train and export the app models: `python3 scripts/train_final.py`

## 📚 Dataset and citation

Trained on the **CID: Cow Images Dataset for Regression and Classification** (17,899 images of
cattle with sex, colour, breed, age, teeth, height, weight and price, collected in Bangladesh).
The images and labels are **not** redistributed here; get them from the authors and check the
dataset repository for its license: <https://github.com/bhuiyanmobasshir94/CID>

~~~bibtex
@inproceedings{shagor2022cid,
  author    = {Shagor, Mobasshir Bhuiya and Alvi, Md Zahidul Haque and Hasan, Khandaker Tabin},
  title     = {{CID}: Cow Images Dataset for Regression and Classification},
  booktitle = {Proceedings of the 2nd International Conference on Computing Advancements (ICCA 2022)},
  publisher = {ACM},
  year      = {2022},
  doi       = {10.1145/3542954.3543018},
  url       = {https://github.com/bhuiyanmobasshir94/CID}
}
~~~

If you use CattleScale, please cite this repository (see `CITATION.cff`) and the dataset above.

## 🙏 Built with

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics),
[PyTorch / torchvision](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/),
[Streamlit](https://streamlit.io/).

## 📄 License

Code: MIT (see `LICENSE`). The CID dataset has its own terms. Note that YOLOv8 (Ultralytics)
is licensed under AGPL-3.0; check its terms before using this project commercially.

## 👤 Author

Md. Thaufiq ([@Thaufiq2004](https://github.com/Thaufiq2004))
