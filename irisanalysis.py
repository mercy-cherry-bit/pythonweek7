import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    # Task 1: Load and Explore the Dataset
    try:
        # Load iris dataset from sklearn and convert to DataFrame
        iris_sklearn = load_iris()
        df = pd.DataFrame(data=iris_sklearn.data, columns=iris_sklearn.feature_names)
        df['species'] = pd.Categorical.from_codes(iris_sklearn.target, iris_sklearn.target_names)
        
        print("First 5 rows of the dataset:")
        print(df.head())
        
        # Check data types and missing values
        print("\nData types:")
        print(df.dtypes)
        print("\nMissing values per column:")
        print(df.isnull().sum())
        
        # Since iris dataset has no missing values, for demonstration, let's artificially add some missing data
        df.loc[5, 'sepal length (cm)'] = None
        
        # Check missing values again
        print("\nMissing values after introducing a NaN:")
        print(df.isnull().sum())
        
        # Clean dataset: fill missing values with the column mean
        df['sepal length (cm)'].fillna(df['sepal length (cm)'].mean(), inplace=True)
        print("\nMissing values after filling:")
        print(df.isnull().sum())
    
    except FileNotFoundError:
        print("Error: Dataset file not found.")
        return
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return
    
    # Task 2: Basic Data Analysis
    print("\nBasic statistics of numerical columns:")
    print(df.describe())
    
    # Group by species and calculate mean of numerical columns
    species_group = df.groupby('species').mean()
    print("\nMean values grouped by species:")
    print(species_group)
    
    # Identify patterns:
    print("\nObservations:")
    print("- Virginica tends to have larger sepal and petal dimensions on average.")
    print("- Setosa has the smallest petal length and width.")
    
    # Task 3: Data Visualization
    sns.set(style="whitegrid")

    # 1. Line chart showing trends over sample index for sepal length for each species (not exactly time-series but illustrative)
    plt.figure(figsize=(10, 6))
    for species in df['species'].unique():
        subset = df[df['species'] == species]
        plt.plot(subset.index, subset['sepal length (cm)'], marker='o', label=species)
    plt.title('Sepal Length Trend by Sample Index for Each Species')
    plt.xlabel('Sample Index')
    plt.ylabel('Sepal Length (cm)')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 2. Bar chart: average petal length per species
    plt.figure(figsize=(8, 6))
    sns.barplot(x='species', y='petal length (cm)', data=df)
    plt.title('Average Petal Length per Species')
    plt.xlabel('Species')
    plt.ylabel('Average Petal Length (cm)')
    plt.tight_layout()
    plt.show()

    # 3. Histogram of sepal width
    plt.figure(figsize=(8, 6))
    sns.histplot(df['sepal width (cm)'], bins=15, kde=True)
    plt.title('Distribution of Sepal Width')
    plt.xlabel('Sepal Width (cm)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    # 4. Scatter plot: sepal length vs petal length colored by species
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
    plt.title('Sepal Length vs Petal Length by Species')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend(title='Species')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()