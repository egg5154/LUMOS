
dim_node = 256
# dim_edge = 256
n_head = dim_node // 32

dim_node_sol = 256

dropout_rate = 0.1
gating_flag = False

global_config = {
    "bf16_flag": True,
    "dropout_flag": True,
    "norm_small": 1e-6,
    "norm_method": "layernorm",
}


net_config = {
    'use_solvent': True,
    'graph_embedding': {
        'atom_embedding': {
            'n_atom_type': 64,
            'n_formal_charge': 3,
            'n_num_H': 5,
            'n_aromaticity': 2,
            'n_hybridization': 9,
            'n_chiral': 4,
        },
        'bond_embedding': {
            'n_bond_type': 22,
            'n_stereo': 7,
            'n_conjugated': 3,
            'n_in_ring': 3,
            'n_graph_distance': 64,
        },
    },
    ### mpn
    'mol_encoder': {
        'hidden_dim': dim_node,
        'activation': 'relu',
        'depth': 10,
        'dropout_rate': dropout_rate,
        'nhead': n_head,
    },
    'sol_encoder': {
        'hidden_dim': dim_node_sol,
        'activation': 'relu',
        'depth': 10,
        'dropout_rate': dropout_rate,
    },
    'cross_attention_module': {
        'hidden_size': dim_node,
        'dropout_rate': dropout_rate,
    },
    'readout': {},
}