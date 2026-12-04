from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN

print("Starting GCN test...", flush=True)

# Load Dataset
loader = Dataset_Loader(None, 'pubmed', '')
loader.dataset_source_folder_path = 'data/stage_5_data/pubmed'

data = loader.load()

# Extract Graph Info
graph = data['graph']

input_dim = graph['X'].shape[1]
num_classes = int(graph['y'].max().item()) + 1

# Initialize GCN
model = Method_GCN(
    'GCN',
    'Graph Convolutional Network',
    input_dim,
    num_classes
)

# Assign Dataset
model.data = data
model.dataset_name = 'pubmed'
# Run training and testing
test_results = model.run()

print("\nFinal Pubmed Test Results:", test_results)