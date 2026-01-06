# You only Rotate Once

YORO is a YOLO V8 nano model finetuned on self curated, diverse images labelled in label studio.

Each image was labelled with the folowing classes

  - Blue
  - Green
  - Orange
  - Red
  - White
  - Yellow
  - cube face

  For a maximim of 7 classes detected per image,

  Certain images in the dataset contained images with non linear oriented bounded boxes, neccesitating the need for an OBB model.

  [Labelling Example](label_example.png)

  On limited hardware resources available to the author, 6th gen i5, the model still manages to reach 0.95 MAP after just 72 epochs
  <Although the validation set is extremely limited(just 5 images in similar scenery to the images in the training set)>

  [Eval Scores](labels.jpg)



