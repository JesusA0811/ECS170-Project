from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

datasets = ['cora', 'citeseer', 'pubmed']

for name in datasets:
    loader = Dataset_Loader(None, name, '')
    print("Dataset name:", repr(loader.dataset_name))
    loader.dataset_source_folder_path = f'data/stage_5_data/{name}'

    data = loader.load()

    graph = data['graph']
    splits = data['train_test_val']

    print(f'\n--- {name.upper()} ---')
    print('Features:', graph['X'].shape)
    print('Labels:', graph['y'].shape)
    print('Adjacency:', graph['utility']['A'].shape)
    print('Training nodes:', len(splits['idx_train']))
    print('Testing nodes:', len(splits['idx_test']))
    print('Validation nodes:', len(splits['idx_val']))