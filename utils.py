from genericpath import exists
from sklearn import metrics as skmetr
from datetime import datetime
import numpy as np
import copy
import glob
import os
import torch

class Option(object):
      
    def __init__(self, my_dict):

        self.dict = my_dict

        for key in my_dict:
            setattr(self, key, my_dict[key])

    def copy(self):
        return Option(copy.deepcopy(self.dict))


METRIC_KEYS = ("ACC", "F1", "AUC")


def metricSummer(metricss, type):
    meanMetrics_seeds = []
    stdMetrics_seeds = []
    for metrics in metricss:
        if not metrics:
            raise ValueError("No fold metrics to summarize.")
        values = {
            key: [fold[type][key] for fold in metrics]
            for key in METRIC_KEYS
        }
        meanMetrics_seeds.append({key: np.mean(values[key]) for key in METRIC_KEYS})
        stdMetrics_seeds.append({key: np.std(values[key]) for key in METRIC_KEYS})
    if not meanMetrics_seeds:
        raise ValueError("No seed metrics to summarize.")
    meanMetric_all = {
        key: np.mean([metric[key] for metric in meanMetrics_seeds])
        for key in METRIC_KEYS
    }
    stdMetric_all = {
        key: np.mean([metric[key] for metric in stdMetrics_seeds])
        for key in METRIC_KEYS
    }
    return meanMetrics_seeds, stdMetrics_seeds, meanMetric_all, stdMetric_all


def metricSummerAcrossSeeds(metricss, type):
    means, stds, overall_mean, _ = metricSummer(metricss, type)
    overall_std = {
        key: np.std([metric[key] for metric in means])
        for key in METRIC_KEYS
    }
    return means, stds, overall_mean, overall_std


def calculateMetric(result):
    labels = np.asarray(result["labels"])
    predictions = np.asarray(result["predictions"])
    probs = np.asarray(result["probs"])
    return {
        "ACC": skmetr.accuracy_score(labels, predictions),
        "F1": skmetr.f1_score(labels, predictions, average="binary", zero_division=0),
        "AUC": skmetr.roc_auc_score(labels, probs[:, 1]),
    }


def calculateMetrics(resultss):
    return [
        [
            {split: calculateMetric(fold[split]) for split in ("train", "test")}
            for fold in results
        ]
        for results in resultss
    ]


def dumpTestResults(testName, hyperParams, modelName, datasetName, metricss, stdAcrossSeeds=False):

    datasetNameToResultFolder = {
        "abide1_aal" : "./Results/ABIDE_I_AAL",
    }

    dumpPrepend = "{}_{}_{}".format(testName, modelName, datetime.today().strftime('%Y-%m-%d-%H-%M-%S'))

    if stdAcrossSeeds:
        meanMetrics_seeds, stdMetrics_seeds, meanMetric_all, stdMetric_all = metricSummerAcrossSeeds(metricss, "test")
    else:
        meanMetrics_seeds, stdMetrics_seeds, meanMetric_all, stdMetric_all = metricSummer(metricss, "test")


    targetFolder = datasetNameToResultFolder[datasetName] + "/{}/{}".format(modelName, dumpPrepend)
    os.makedirs(targetFolder, exist_ok=True)    

    metricFile = open(targetFolder + "/" + dumpPrepend + "_metricss.txt", "w")
    metricFile.write("\n \n \n \n")
    for metrics in metricss:
        metricFile.write("\n \n")
        for metric in metrics:
            metricFile.write("\n{}".format(metric))
    metricFile.close()

    summaryMetricFile = open(targetFolder + "/" + dumpPrepend + "_summaryMetrics.txt", "w")
    summaryMetricFile.write("\n MEAN METRICS PER SEED \n \n")
    summaryMetricFile.write("{}".format(meanMetrics_seeds))
    summaryMetricFile.write("\n \n \n STD METRICS PER SEED \n \n")
    summaryMetricFile.write("{}".format(stdMetrics_seeds))
    summaryMetricFile.write("\n MEAN METRICS \n \n")
    summaryMetricFile.write("{}".format(meanMetric_all))
    summaryMetricFile.write("\n \n \n STD METRICS \n \n")
    summaryMetricFile.write("{}".format(stdMetric_all))
    summaryMetricFile.close()


    hyperParamFile = open(targetFolder + "/" + dumpPrepend + "_hyperParams.txt", "w")
    for key in vars(hyperParams):
        hyperParamFile.write("\n{} : {}".format(key, vars(hyperParams)[key]))
    hyperParamFile.close()

    torch.save(metricss, targetFolder + "/" + dumpPrepend + ".save")
