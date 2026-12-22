// Made by build_data.py from the project files. Do not edit by hand.
window.PROJECT = {
 "scores": {
  "source": "test",
  "time": "2026-12-18T10:53:19",
  "model_time": 1797523518.901072,
  "imgsz": 960,
  "images": 139,
  "precision": 0.6688,
  "recall": 0.6924,
  "map50": 0.6642,
  "per_class": {
   "solder_bridge": {
    "precision": 0.4279,
    "recall": 0.2,
    "map50": 0.212,
    "boxes": 50
   },
   "insufficient_solder": {
    "precision": 0.7797,
    "recall": 0.8462,
    "map50": 0.7753,
    "boxes": 52
   },
   "excess_solder": {
    "precision": 0.6317,
    "recall": 0.8,
    "map50": 0.802,
    "boxes": 15
   },
   "missing_component": {
    "precision": 0.6449,
    "recall": 0.7719,
    "map50": 0.6791,
    "boxes": 57
   },
   "component_shift": {
    "precision": 0.8598,
    "recall": 0.8438,
    "map50": 0.8528,
    "boxes": 32
   }
  }
 },
 "training": {
  "time": "2026-12-17T21:35:32",
  "started": "2026-12-17T15:04:21",
  "epochs": 60,
  "imgsz": 960,
  "checked_photos": []
 },
 "split": {
  "train": 650,
  "val": 139,
  "test": 139
 },
 "curve": [
  0.1097,
  0.0875,
  0.1226,
  0.102,
  0.1324,
  0.1946,
  0.1909,
  0.1954,
  0.2338,
  0.1934,
  0.2634,
  0.2274,
  0.2935,
  0.2807,
  0.3622,
  0.3371,
  0.3655,
  0.4034,
  0.3749,
  0.398,
  0.413,
  0.4428,
  0.393,
  0.4271,
  0.4289,
  0.3974,
  0.4411,
  0.4152,
  0.4476,
  0.4316,
  0.4567,
  0.4521,
  0.4798,
  0.4882,
  0.4996,
  0.4614,
  0.4486,
  0.4979,
  0.488,
  0.5085,
  0.5202,
  0.5259,
  0.5126,
  0.5167,
  0.52,
  0.5082,
  0.5292,
  0.5154,
  0.511,
  0.5257,
  0.5063,
  0.5049,
  0.5193,
  0.5091,
  0.5255,
  0.5502,
  0.5331,
  0.5323,
  0.536,
  0.5288
 ],
 "checks": {
  "total": 67,
  "fail": 30,
  "median": 0.22
 },
 "data": {
  "batches": [
   {
    "name": "CHECKED",
    "photos": 55,
    "good": 14,
    "boxes": 133
   },
   {
    "name": "CS",
    "photos": 124,
    "good": 0,
    "boxes": 204
   },
   {
    "name": "ES",
    "photos": 57,
    "good": 0,
    "boxes": 108
   },
   {
    "name": "GPB",
    "photos": 198,
    "good": 198,
    "boxes": 0
   },
   {
    "name": "IS",
    "photos": 141,
    "good": 0,
    "boxes": 378
   },
   {
    "name": "MS",
    "photos": 190,
    "good": 0,
    "boxes": 341
   },
   {
    "name": "SB",
    "photos": 89,
    "good": 0,
    "boxes": 372
   }
  ],
  "boxes": {
   "insufficient_solder": 511,
   "component_shift": 183,
   "excess_solder": 96,
   "missing_component": 386,
   "solder_bridge": 360
  },
  "photos": 854,
  "good": 212
 },
 "app": {
  "test": {
   "found": 129,
   "total": 206
  },
  "conf": 0.35,
  "imgsz": 960
 }
};
