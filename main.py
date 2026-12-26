import argparse
import json
import torch


from utils import Option, metricSummer, calculateMetrics, dumpTestResults

parser = argparse.ArgumentParser()

parser.add_argument(
    "-d",
    "--dataset",
    type=str,
    default="abide1_aal",
    choices=["abide1_aal"],
)
parser.add_argument("-m", "--model", type=str, default="SemSculpt",
                    choices=["SemSculpt"])
parser.add_argument("--device", type=int, default=0)
parser.add_argument(
    "--name",
    type=str,
    default="semsculpt_abide1_aal_adg_htm_sss_10fold_100ep_refit"
)
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--params-json", "--params_json", dest="params_json", type=str, default=None)
parser.add_argument("--save-checkpoints", dest="save_checkpoints", action="store_true", default=False,
                    help="Save one final refitted checkpoint per fold for later visualization.")
parser.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false",
                    help="Disable checkpoint saving.")
parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                    help="Root directory for checkpoints when --save-checkpoints is used.")

argv = parser.parse_args()

from config import datasetDetailsDict, getHyper_SemSculpt
from train import run_SemSculpt

print("\nTest model is {}".format(argv.model))


datasetName = argv.dataset
datasetDetails = dict(datasetDetailsDict[datasetName])
hyperParams = getHyper_SemSculpt()

if("roiDim" in datasetDetails):
    hyperParams.dim = datasetDetails["roiDim"]
    hyperParams.dict["dim"] = datasetDetails["roiDim"]

params = json.loads(argv.params_json) if argv.params_json is not None else {}
for key, value in params.items():
    if hasattr(hyperParams, key):
        setattr(hyperParams, key, value)
        hyperParams.dict[key] = value
    elif key in datasetDetails:
        datasetDetails[key] = value

hyperParams.threshold = argv.threshold
hyperParams.dict["threshold"] = argv.threshold

print("Dataset details : {}".format(datasetDetails))

resultss = []

seeds = [0]


for i, seed in enumerate(seeds):

    torch.manual_seed(seed)

    print("Running the model with seed : {}".format(seed))
    results = run_SemSculpt(
        hyperParams,
        Option({
            **datasetDetails,
            "datasetSeed": seed,
            "threshold": argv.threshold,
            "checkpointDir": argv.checkpoint_dir if argv.save_checkpoints else None,
            "checkpointName": argv.name
        }),
        device="cuda:{}".format(argv.device)
    )

    resultss.append(results)
    


metricss = calculateMetrics(resultss) 
meanMetrics_seeds, stdMetrics_seeds, meanMetric_all, stdMetric_all = metricSummer(metricss, "test")

dumpTestResults(argv.name, hyperParams, argv.model, datasetName, metricss)
print(meanMetrics_seeds)
print("\n\nmeanMetrics_all : {}".format(meanMetric_all))
print("stdMetric_all : {}".format(stdMetric_all))
