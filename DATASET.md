# Dataset source and license

This project uses the **Real and Fake Face Detection** dataset published by `ciplab` on Kaggle:

- Dataset: <https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection>
- Kaggle dataset API reports license: **CC BY-NC-SA 4.0**.
- Archive supplied files in `training_real/` and `training_fake/`; for this project they are renamed to `real/` and `fake/` inside `datasets/real-fake-face-detection.zip`.
- The archive contains 1,081 real and 960 manipulated images. The original archive included duplicate directory trees; the project archive keeps one copy of each image.

The dataset is redistributed under its stated noncommercial, attribution, and share-alike terms. See the [Creative Commons BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the Kaggle page for the source terms. Cite the Kaggle dataset when presenting results.

The label `fake` comes from the source dataset and includes manipulated face images. It should not be described as a comprehensive benchmark of present-day AI-generated imagery. Results here describe only this dataset and the selected pretrained model.
