# SyRIP changelog

## v1.1 (2026-11)

Built from the two v1.0 downloads (`SyRIP.zip`, `syrip_for_train.zip`) by
`tools/syrip/build_syrip_v1_1.py`. No image is modified; only labels and split
membership change. Issues were first reported in a student reproduction of FiDIP
(A. Buchele, Nov 2026, https://github.com/abuchele/Infant-Pose-Estimation).

### Fixed

- **Synthetic training labels (1000 images).** `syrip_for_train.zip` shipped a
  train annotation file (dated 2021-11-30) whose labels for all 1000 synthetic
  images, `train10000.jpg` to `train10999.jpg`, belong to a different render
  batch. The median per-image maximum keypoint error is 26% of the image
  diagonal, and 46 entries also had the wrong width/height. v1.1 uses the
  correct labels from `SyRIP.zip` (`200R_1000S`, dated 2020-11-15). The 200
  real training labels were already identical in both files.
- **`test11.jpg`.** The copy in `syrip_for_train.zip` is 2048×2048, but its
  annotation is for the 1536×2048 original. v1.1 uses the `SyRIP.zip` copy.
  The wrong copy lowers the released FiDIP HRNet-W48 model's Test100 AP from
  0.936 to 0.921.
- **`test83.jpg`, `test84.jpg` labels.** Test100 and Test500 disagreed on
  these two images (up to 64 px and 92 px). v1.1 uses the Test500 labels in
  both sets: they fit the body better and mark hidden joints as occluded.

### Removed

- **Train/test duplicates (4 images).** `test20`, `test42`, `test46` and
  `test50` are byte-identical to the training images `train00073`,
  `train00315`, `train00272` and `train00340`. They are removed from the test
  sets, and training data is unchanged:
  - Test100: 100 → **96** images.
  - Test500: 500 → **496** images.

  The removed pairs are listed in `dedup_report.json`.
- **300 unlabelled real images** in `images/train_infant`. No annotation file
  references them, and 200 of them are byte-identical copies of Test500
  images. Only images listed in an annotation file are shipped, so
  `train_infant` now has 1200 images.

### Added

- `validate500_infant` split (Test500) in the FiDIP layout, next to
  `validate_infant` (Test100).
- `MANIFEST.md5` (checksum of every file), `dedup_report.json`, and
  `build_info.json` (md5 of the v1.0 source annotation files).

### Known issues (not changed in v1.1)

- **Pre-training labels (`train_pre_infant`).** In 2527 of the 4057 images, the
  keypoints/bboxes fall outside the image: all 2028 SURREAL images and 499 of
  the 2029 COCO images, e.g. a bbox at x=491 in a 352 px wide image. Image
  sizes do match the json. This split only trains the domain classifier, but
  the loader crops each sample around its bbox, so those samples are mostly
  padding. Shipped unchanged pending a re-export from the source datasets.

- **Shared source videos.** Many real images come from the same online videos.
  Some train and test images are different frames of the same clip, e.g.
  `train00047`/`test7` and `train00170`/`test199`. They are not exact copies,
  but train and test are not independent at the video level.
- **Duplicates inside Test500.** Three pairs are byte-identical: `test7`=`test222`,
  `test56`=`test217`, `test345`=`test349`. They are kept to stay comparable
  with earlier Test500 numbers.
- **Test500 is saturated.** Zero-shot COCO HRNet-W48 already reaches 0.980 AP,
  and every fine-tuned model scores 0.979–0.984, so it does not separate
  models. Test100, the harder subset, is the main benchmark.

### Numbering

Results on v1.0 Test100 (100 images) are not directly comparable to v1.1
Test100 (96 images). Report the dataset version alongside AP.
