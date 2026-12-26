import random

import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split

from .preprocessing import abide1Loader, _sampleCropStart, normalize_roi_signal

def _buildKFoldIndices(kFold, data, labels, fold, validationFoldOffset):
    foldTestIndices = [
        testIdx
        for _, testIdx in kFold.split(data, labels)
    ]
    foldCount = len(foldTestIndices)
    if foldCount < 3:
        raise ValueError("At least three folds are required for train/validation/test splitting")

    testFold = fold
    validationFold = (fold + validationFoldOffset) % foldCount
    if validationFold == testFold:
        raise ValueError("Validation fold must be different from the test fold")

    testIdx = np.asarray(foldTestIndices[testFold])
    valIdx = np.asarray(foldTestIndices[validationFold])

    trainMask = np.ones(len(data), dtype=bool)
    trainMask[testIdx] = False
    trainMask[valIdx] = False
    trainIdx = np.flatnonzero(trainMask)

    return trainIdx, valIdx, testIdx

def getDataset_test(options):
    return SupervisedDataset_test(options)

class SupervisedDataset_test(Dataset):
    
    def __init__(self, datasetDetails):

        self.batchSize = datasetDetails.batchSize
        self.dynamicLength = datasetDetails.dynamicLength
        self.foldCount = datasetDetails.foldCount
        self.validationFoldOffset = getattr(datasetDetails, "validationFoldOffset", 1)
        self.splitRatio = getattr(datasetDetails, "splitRatio", None)
        self.evalCropMode = getattr(datasetDetails, "evalCropMode", "random")

        self.seed = datasetDetails.datasetSeed
        self.splitSeed = getattr(datasetDetails, "splitSeed", self.seed)

        if datasetDetails.datasetName != "abide1":
            raise ValueError(
                "This submission only supports ABIDE1, got: {}".format(
                    datasetDetails.datasetName
                )
            )

        self.kFold = StratifiedKFold(datasetDetails.foldCount, shuffle=False, random_state=None) if datasetDetails.foldCount is not None else None
        self.k = None

        loaded = abide1Loader(datasetDetails.atlas, datasetDetails.targetTask)
        if len(loaded) == 4:
            self.data, self.labels, self.subjectIds, self.sites = loaded
        else:
            self.data, self.labels, self.subjectIds = loaded
            self.sites = None

        dataSeed = self.splitSeed if self.splitRatio is not None else self.seed
        random.Random(dataSeed).shuffle(self.data)
        random.Random(dataSeed).shuffle(self.labels)
        random.Random(dataSeed).shuffle(self.subjectIds)
        if self.sites is not None:
            random.Random(dataSeed).shuffle(self.sites)

        self.targetData = None
        self.targetLabel = None
        self.targetSubjIds = None
        self.targetSites = None

        self.randomRanges = None

        self.trainIdx = None
        self.valIdx = None
        self.testIdx = None
        self.splitIndices = None

    def __len__(self):
        return len(self.data) if isinstance(self.targetData, type(None)) else len(self.targetData)


    def get_nOfTrains_perFold(self, fold=0):
        if self.splitRatio is not None:
            self._buildSplitIndices()
            return len(self.splitIndices["train"])
        if(self.foldCount != None):
            trainIdx, _, _ = _buildKFoldIndices(
                self.kFold,
                self.data,
                self.labels,
                fold,
                self.validationFoldOffset
            )
            return len(trainIdx)
        else:
            return len(self.data)        

    def _buildSplitIndices(self):
        if self.splitIndices is not None:
            return

        trainRatio, valRatio, testRatio = self.splitRatio
        allIdx = list(range(len(self.data)))

        trainValIdx, testIdx = train_test_split(
            allIdx,
            test_size=testRatio,
            random_state=self.splitSeed,
            shuffle=True,
            stratify=self.labels
        )

        trainIdx, valIdx = train_test_split(
            trainValIdx,
            test_size=valRatio / (trainRatio + valRatio),
            random_state=self.splitSeed + 1,
            shuffle=True,
            stratify=[self.labels[idx] for idx in trainValIdx]
        )

        random.Random(self.splitSeed).shuffle(trainIdx)
        self.splitIndices = {"train": trainIdx, "val": valIdx, "test": testIdx}

    def setSplit(self, split):
        self._buildSplitIndices()

        targetIdx = self.splitIndices[split]
        self.train = split == "train"
        self.trainIdx = self.splitIndices["train"]
        self.valIdx = self.splitIndices["val"]
        self.testIdx = self.splitIndices["test"]

        self.targetData = [self.data[idx] for idx in targetIdx]
        self.targetLabels = [self.labels[idx] for idx in targetIdx]
        self.targetSubjIds = [self.subjectIds[idx] for idx in targetIdx]

        if (
            not isinstance(self.dynamicLength, type(None))
            and self.evalCropMode != "center"
        ):
            np.random.seed(self.seed + 1)
            self.randomRanges = [
                [_sampleCropStart(self.data[idx].shape[-1], self.dynamicLength) for k in range(9999)]
                for idx in targetIdx
            ]

    def getSplit(self, split):
        self.setSplit(split)
        return DataLoader(self, batch_size=self.batchSize, shuffle=False)

    def setFold(self, fold, split="train"):

        self.k = fold
        self.train = split == "train"

        if split not in {"train", "val", "test"}:
            raise ValueError("Unknown fold split: {}".format(split))
        if self.foldCount is None:
            if split != "train":
                raise ValueError("Validation/test folds require foldCount")
            trainIdx = np.arange(len(self.data))
            valIdx = np.asarray([], dtype=int)
            testIdx = np.asarray([], dtype=int)
        else:
            trainIdx, valIdx, testIdx = _buildKFoldIndices(
                self.kFold,
                self.data,
                self.labels,
                fold,
                self.validationFoldOffset
            )

        self.trainIdx = trainIdx
        self.valIdx = valIdx
        self.testIdx = testIdx

        targetIdx = {
            "train": trainIdx,
            "val": valIdx,
            "test": testIdx,
        }[split]
        targetIdx = np.asarray(targetIdx).copy()
        if split == "train":
            random.Random(self.seed).shuffle(targetIdx)

        self.targetData = [self.data[idx] for idx in targetIdx]
        self.targetLabels = [self.labels[idx] for idx in targetIdx]
        self.targetSubjIds = [self.subjectIds[idx] for idx in targetIdx]

        if (
            not isinstance(self.dynamicLength, type(None))
            and self.evalCropMode != "center"
        ):
            np.random.seed(self.seed + 1)
            self.randomRanges = [
                [_sampleCropStart(self.data[idx].shape[-1], self.dynamicLength) for k in range(9999)]
                for idx in targetIdx
            ]

    def getFold(self, fold, split="train"):
        self.setFold(fold, split)
        return DataLoader(self, batch_size=self.batchSize, shuffle=False)


    def __getitem__(self, idx):
        
        subject = self.targetData[idx]
        label = self.targetLabels[idx]
        subjId = self.targetSubjIds[idx]


        timeseries = normalize_roi_signal(subject)

        if self.evalCropMode == "center":
            samplingInit = max(0, (timeseries.shape[1] - self.dynamicLength) // 2)
        else:
            samplingInit = self.randomRanges[idx].pop()

        timeseries = timeseries[:, samplingInit : samplingInit + self.dynamicLength]
        return {"timeseries" : timeseries.astype(np.float32), "label" : label, "subjId" : subjId}


def getDataset(options):
    return SupervisedDataset(options)

class SupervisedDataset(Dataset):

    def __init__(self, datasetDetails):

        self.batchSize = datasetDetails.batchSize
        self.dynamicLength = datasetDetails.dynamicLength
        self.foldCount = datasetDetails.foldCount
        self.validationFoldOffset = getattr(datasetDetails, "validationFoldOffset", 1)
        self.splitRatio = getattr(datasetDetails, "splitRatio", None)
        self.evalCropMode = getattr(datasetDetails, "evalCropMode", "random")

        self.seed = datasetDetails.datasetSeed
        self.splitSeed = getattr(datasetDetails, "splitSeed", self.seed)

        if datasetDetails.datasetName != "abide1":
            raise ValueError(
                "This submission only supports ABIDE1, got: {}".format(
                    datasetDetails.datasetName
                )
            )

        self.kFold = StratifiedKFold(datasetDetails.foldCount, shuffle=False,
                                     random_state=None) if datasetDetails.foldCount is not None else None
        self.k = None

        loaded = abide1Loader(datasetDetails.atlas, datasetDetails.targetTask)
        if len(loaded) == 4:
            self.data, self.labels, self.subjectIds, self.sites = loaded
        else:
            self.data, self.labels, self.subjectIds = loaded
            self.sites = None

        dataSeed = self.splitSeed if self.splitRatio is not None else self.seed
        random.Random(dataSeed).shuffle(self.data)
        random.Random(dataSeed).shuffle(self.labels)
        random.Random(dataSeed).shuffle(self.subjectIds)
        if self.sites is not None:
            random.Random(dataSeed).shuffle(self.sites)

        self.targetData = None
        self.targetLabel = None
        self.targetSubjIds = None
        self.targetSites = None

        self.randomRanges = None

        self.trainIdx = None
        self.valIdx = None
        self.testIdx = None
        self.splitIndices = None

    def __len__(self):
        return len(self.data) if isinstance(self.targetData, type(None)) else len(self.targetData)

    def get_nOfTrains_perFold(self, fold=0):
        if self.splitRatio is not None:
            self._buildSplitIndices()
            return len(self.splitIndices["train"])
        if (self.foldCount != None):
            trainIdx, _, _ = _buildKFoldIndices(
                self.kFold,
                self.data,
                self.labels,
                fold,
                self.validationFoldOffset
            )
            return len(trainIdx)
        else:
            return len(self.data)

    def _buildSplitIndices(self):
        if self.splitIndices is not None:
            return

        trainRatio, valRatio, testRatio = self.splitRatio
        allIdx = list(range(len(self.data)))

        trainValIdx, testIdx = train_test_split(
            allIdx,
            test_size=testRatio,
            random_state=self.splitSeed,
            shuffle=True,
            stratify=self.labels
        )

        trainIdx, valIdx = train_test_split(
            trainValIdx,
            test_size=valRatio / (trainRatio + valRatio),
            random_state=self.splitSeed + 1,
            shuffle=True,
            stratify=[self.labels[idx] for idx in trainValIdx]
        )

        random.Random(self.splitSeed).shuffle(trainIdx)
        self.splitIndices = {"train": trainIdx, "val": valIdx, "test": testIdx}

    def setSplit(self, split):
        self._buildSplitIndices()

        targetIdx = self.splitIndices[split]
        self.train = split == "train"
        self.trainIdx = self.splitIndices["train"]
        self.valIdx = self.splitIndices["val"]
        self.testIdx = self.splitIndices["test"]

        self.targetData = [self.data[idx] for idx in targetIdx]
        self.targetLabels = [self.labels[idx] for idx in targetIdx]
        self.targetSubjIds = [self.subjectIds[idx] for idx in targetIdx]

        if self.train and not isinstance(self.dynamicLength, type(None)):
            np.random.seed(self.seed + 1)
            self.randomRanges = [
                [_sampleCropStart(self.data[idx].shape[-1], self.dynamicLength) for k in range(9999)]
                for idx in targetIdx
            ]

    def getSplit(self, split):
        self.setSplit(split)
        if self.train:
            return DataLoader(self, batch_size=self.batchSize, shuffle=False)
        return DataLoader(self, batch_size=1, shuffle=False)

    def setFold(self, fold, split="train"):

        self.k = fold
        self.train = split in {"train", "trainval"}

        if split not in {"train", "val", "test", "trainval"}:
            raise ValueError("Unknown fold split: {}".format(split))
        if self.foldCount is None:
            if split != "train":
                raise ValueError("Validation/test folds require foldCount")
            trainIdx = np.arange(len(self.data))
            valIdx = np.asarray([], dtype=int)
            testIdx = np.asarray([], dtype=int)
        else:
            trainIdx, valIdx, testIdx = _buildKFoldIndices(
                self.kFold,
                self.data,
                self.labels,
                fold,
                self.validationFoldOffset
            )

        self.trainIdx = trainIdx
        self.valIdx = valIdx
        self.testIdx = testIdx

        targetIdx = {
            "train": trainIdx,
            "trainval": np.sort(np.concatenate((trainIdx, valIdx))),
            "val": valIdx,
            "test": testIdx,
        }[split]
        targetIdx = np.asarray(targetIdx).copy()
        if self.train:
            random.Random(self.seed).shuffle(targetIdx)
        self.activeIdx = targetIdx.copy()

        self.targetData = [self.data[idx] for idx in targetIdx]
        self.targetLabels = [self.labels[idx] for idx in targetIdx]
        self.targetSubjIds = [self.subjectIds[idx] for idx in targetIdx]

        if (self.train and not isinstance(self.dynamicLength, type(None))):
            np.random.seed(self.seed + 1)
            self.randomRanges = [
                [_sampleCropStart(self.data[idx].shape[-1], self.dynamicLength) for k in range(9999)] for idx in
                targetIdx]

    def getFold(self, fold, split="train"):

        self.setFold(fold, split)

        if self.train:
            return DataLoader(self, batch_size=self.batchSize, shuffle=False)
        else:
            return DataLoader(self, batch_size=1, shuffle=False)

    def __getitem__(self, idx):

        subject = self.targetData[idx]
        label = self.targetLabels[idx]
        subjId = self.targetSubjIds[idx]

        timeseries = normalize_roi_signal(subject)

        if (self.train and not isinstance(self.dynamicLength, type(None))):
            if (timeseries.shape[1] < self.dynamicLength):
                print(timeseries.shape[1], self.dynamicLength)

            samplingInit = self.randomRanges[idx].pop()

            timeseries = timeseries[:, samplingInit: samplingInit + self.dynamicLength]

        return {"timeseries": timeseries.astype(np.float32), "label": label, "subjId": subjId}
