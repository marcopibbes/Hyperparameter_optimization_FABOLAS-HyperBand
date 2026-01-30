import torch.nn as nn
import torch.optim as optim
from hyperband import HyperbandHPO 
from fabolas2 import FabolasHPO


configs = {
    "OPTIMIZER": [FabolasHPO], #HyperbandHPO],#,
    "RESOURCES": ["epochs"],
    "OPT_HYPERPARAMS":  [
        #{
        #    "R": 20,
        #    "eta": 4
        #}#,
        {
            "max_resources": 1100,
            "resource_per_config": 30,  # times TIME_UNIT seconds
            "n_configs": 15
        }       
    ],
    "DOMAINS": {
        
        #MLP
        "num_layers": (1, 5, "integer"),
        "hidden_units": (32, 256, "integer"),
        "dropout_rate": (0.0, 0.5, "continuous"),
        "activation_function": ([nn.ReLU, nn.Sigmoid, nn.Tanh], "categorical"),
       
        #ResCNN
        #"depth": (6, 12, "integer"),  
        #"channel_progression": ([[32, 64, 128], [32, 64, 128, 256], [64, 128, 256, 512]], "categorical"),
        #"use_batch_norm": ([True, False], "categorical"),
        #"kernel": ([3, 5], "categorical"),  
        #"pool_kernel": ([2, 3], "categorical"), 
        #"activation_function": ([nn.ReLU, nn.LeakyReLU, nn.ELU], "categorical"),
        #"dropout_rate": (0.0, 0.3, "continuous"),
        #"mlp_hidden_dim": (128, 1024, "integer"),
        #"mlp_dropout": (0.0, 0.7, "continuous"), 
        

        "learning_rate": (1e-5, 1e-2, "continuous"),
        #"batch_size": (16, 128, "integer"),
        "optimizer": ([optim.Adam, optim.SGD, optim.RMSprop], "categorical"),

        
    },
    "DATASET": "mnist",
    "N_RUNS": 3,
    "TIME_UNIT": 1,
    }
