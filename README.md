# Hidden Influencer Detection

A hybrid deep learning approach to identifying hidden influencers on social media using graph embeddings, network features and user attributes.

## Model Architecture

The model combines:
- **Node2Vec:** Generates graph-based user embeddings.
- **Spatial CNN:** Extracts patterns from static user and graph features.
- **Temporal Transformer:** Learns patterns from graph-derived structural features.
- **Feature Fusion:** Combines representations to classify hidden influencers.

## Tech Stack
Python, PyTorch, PyTorch Geometric, Node2Vec, NetworkX, Pandas, Scikit-learn.

## Datasets

The project uses Twitter and YouTube datasets containing:
- User node features
- User interaction edges
- Graph structures
- Platform metadata

Upload the required dataset files to the Google Colab environment before running the notebook.

## Execution

1. Open the notebook in Google Colab.
2. Install the required dependencies.
3. Upload the Twitter and YouTube dataset files.
4. Run the cells sequentially to preprocess data, generate graph embeddings, train the model and perform inference.

## Outputs

- `best_model.pt` – Trained model weights.
- `node2vec_model.bin` – Trained Node2Vec model.
- `node2vec_embeddings.npy` – Graph embeddings.
- `labels_generated.csv` – Generated user labels.
- `predictions_out_of_sample.csv` – Inference results.

## Note

Hidden-influencer labels are generated using heuristic criteria based on user features and graph metrics. They should not be interpreted as independently verified ground-truth labels.
