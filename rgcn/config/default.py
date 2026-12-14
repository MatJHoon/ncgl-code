default_dict = {
    'model': {
        'n_layer': 1,
        'enc_dim': 512,
        'hidden_dim_com': [512, 1024, 1024, 2048],
        'pred_dim_com': [1024, 2048],
        'sc': 'gsc',
        'act': 'prelu',
        'num_relations': 6,
        'aggr': 'add',
        'dropout': 0.2
    },
    'train': {
        'target_prop': ['IE', 'EA'],
        'optim_prop': ['EA'],
        'optim_dir': [-1],
        'batch_size': 32,
        'save_r2': [0.7, 0.5, 1],
        'unc': False,
        'lr': 0.0005,
        'epoch': 200,
        'loss': 'mse',
        'optimizer': 'adamw'
    },
    'monte': {
        'val_iter': 30
    },
    'infer': {
        'infer_iter': 3,
        'MPI': True
    },
    'active': {
        'cycle': 1,
        'max_ring': -1,
        'max_chain': -1,
        'sub': False,
        'exc': False,
        'planar': False,
        'q_weight': -1,
        'g_weight': -1,
        'top_score': 5000,
        'n_query': 300,
        'gen_ratio': 0.1,
        'n_gen': [2500, 1000, 1000, 500],
        'finger': 'topology',
        'simil': 'tanimoto',
        'bit': 2048,
        'exc_prop': {}
    }
}

instance_dict = {
    'model': {
        'n_layer': {'type': int, 'list': False},
        'enc_dim': {'type': int, 'list': False},
        'hidden_dim_com': {'type': int, 'list': True},
        'pred_dim_com': {'type': int, 'list': True},
        'sc': {'type': str, 'list': False},
        'act': {'type': str, 'list': False},
        'num_relations': {'type': int, 'list': False},
        'aggr': {'type': str, 'list': False},
        'dropout': {'type': float, 'list': False}
    },

    'train': {
        'target_prop': {'type': str, 'list': True},
        'optim_prop': {'type': str, 'list': True},
        'optim_dir': {'type': int, 'list': True},
        'batch_size': {'type': int, 'list': False},
        'save_r2': {'type': float, 'list': True},
        'unc': {'type': bool, 'list': False},
        'lr': {'type': float, 'list': False},
        'epoch': {'type': int, 'list': False},
        'loss': {'type': str, 'list': False},
        'optimizer': {'type': str, 'list': False}
    },

    'monte': {
        'val_iter': {'type': int, 'list': False}
    },

    'infer': {
        'infer_iter': {'type': int, 'list': False},
        'MPI': {'type': bool, 'list': False}
    },

    'active': {
        'cycle': {'type': int, 'list': False},
        'max_ring': {'type': int, 'list': False},
        'max_chain': {'type': int, 'list': False},
        'sub': {'type': bool, 'list': False},
        'exc': {'type': bool, 'list': False},
        'planar': {'type': bool, 'list': False},
        'q_weight': {'type': float, 'list': False},
        'g_weight': {'type': float, 'list': False},
        'top_score': {'type': int, 'list': False},
        'n_query': {'type': int, 'list': False},
        'gen_ratio': {'type': float, 'list': False},
        'n_gen': {'type': int, 'list': True},
        'finger': {'type': str, 'list': False},
        'simil': {'type': str, 'list': False},
        'bit': {'type': int, 'list': False},
        'exc_prop': {'type': dict, 'list': False}
    }
}
