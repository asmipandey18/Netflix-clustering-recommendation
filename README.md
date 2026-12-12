# Netflix Movie and TV Show Clustering and Recommendation System

A machine learning project that groups Netflix movies and TV shows using K-Means clustering and recommends similar titles based on feature similarity.

## Dataset and Technology Stack

- **Dataset:** Kaggle – Netflix Movies and TV Shows (8,807 titles)
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Project Workflow

1. **Data Cleaning:** Handled missing values and corrected 3 records where duration was incorrectly stored in the rating column.
2. **Feature Engineering:** Extracted duration, standardized duration separately for Movies and TV Shows, encoded content type and maturity rating groups, and selected the 15 most frequent genres.
3. **Dimensionality Reduction:** Applied Principal Component Analysis (PCA), reducing 21 features to 10 components while retaining 88.1% of the variance.
4. **Clustering:** Applied K-Means and evaluated K values from 2 to 11 using the Elbow Method and Silhouette Score. Selected K = 8 for the final experiment.
5. **Recommendation:** Finds titles in the same cluster and recommends the five nearest titles using Euclidean distance in PCA feature space.

## Results

### Model Evaluation

- Number of clusters: 8
- PCA components: 10
- Variance retained: 88.1%
- Silhouette score at K = 8: 0.275

### Clustering Visualizations

**Elbow and Silhouette Analysis**

![Elbow and Silhouette](elbow_silhouette.png)

**K-Means Cluster Visualization**

![Netflix Clusters](clusters_scatter.png)

### Cluster Interpretation

| Cluster | Size | Cluster Name |
|---|---:|---|
| 0 | 2,109 | Teen International Movies |
| 1 | 1,086 | Adult TV Dramas and Crime |
| 2 | 587 | Kids' TV and Short Content |
| 3 | 941 | Teen TV Shows |
| 4 | 1,357 | Adult Movies – Comedy and Documentaries |
| 5 | 865 | Mixed-Rating Movies and Documentaries |
| 6 | 682 | Teen-Oriented Mixed Content |
| 7 | 1,180 | Adult Drama and Independent Movies |

### Recommendation Example

**Input title:** Narcos

**Recommended titles:**
1. StartUp
2. Marvel's Jessica Jones
3. The Sinner
4. Ozark
5. Designated Survivor

## Limitations

- The silhouette score (0.275) indicates that some clusters overlap.
- Maturity rating features have a strong influence on cluster formation.
- Recommendations depend on the selected features and clustering results.
- The system currently uses structured metadata rather than detailed plot descriptions.

## Future Improvements

- Apply TF-IDF to Netflix descriptions to capture plot similarity.
- Experiment with other clustering algorithms such as DBSCAN.
- Build a recommendation API using FastAPI or Flask.
- Explore different feature combinations to improve recommendation quality.

## How to Run

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the project:

   ```bash
   python main.py
   ```

## Author

**Asmi Pandey**
