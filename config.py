from utils import Option

def getHyper_SemSculpt():

    hyperDict = {

            "weightDecay" : 1e-4,

            "lr" : 1e-4,
            "minLr" : 1e-6,
            "maxLr" : 1.5e-4,

            "nOfLayers" : 3,
            "dim" : 116,

            "numHeads" : 8,
            "headDim" : 16,

            "windowSize" : 8,
            "use_odd_window_receptive_fix" : False,
            "allow_partial_windows" : False,
            "shiftCoeff" : 1.0,

            "mlpRatio" : 1.0,
            "attentionBias" : True,
            "drop" : 0.4,
            "attnDrop" : 0.4,

            "use_adg" : True,
            "adg_hidden_dim" : 64,
            "adg_window_size" : 8,
            "adg_dropout" : 0.1,
            "adg_alpha" : 0.05,
            "adg_return_adjacency" : True,

            "use_sss" : True,
            "use_sss_loss" : True,
            "sss_embedding_path" : "data/AAL116_cot_qwen25_7b_biomedbert_embeddings.pt",
            "sss_text_dim" : 768,
            "sss_roi_dim" : 64,
            "sss_hidden_dim" : 128,
            "sss_projection_dim" : 64,
            "sss_tau" : 0.07,
            "sss_lambda" : 0.007,
    }

    return Option(hyperDict)

datasetDetailsDict = {
    "abide1_aal" : {
        "datasetName" : "abide1",
        "targetTask" : "disease",
        "nOfClasses" : 2,
        "dynamicLength" : 128,
        "foldCount" : 10,
        "validationFoldOffset" : 1,
        "evalCropMode" : "center",
        "atlas" :"aal",
        "roiDim" : 116,
        "nOfEpochs" : 100,
        "batchSize" : 128
    },
}
