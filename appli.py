import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA #Importing PCA to reduce the dimensionality of our data
from sklearn.ensemble import IsolationForest
import plotly.express as px


def main():

    # nom du site 

    st.title("Détection de zones polluées")
    st.subheader("algorithme de k-means et isolation forest")

    with st.sidebar:
        st.image("logo.jpg", width=200)


# ============================
# 1) Upload du fichier (widget)
# ============================
    uploaded_file = st.file_uploader("Importer un fichier Excel (.xls, .xlsx)", type=["xls", "xlsx"])


# ============================
# 2) Lecture du fichier (fonction cachée)
# ============================
    @st.cache_data
    def load_data(file):
        return pd.read_excel(file, engine='openpyxl')


# ============================
# 3) Utilisation
# ============================
    data_clush = None  # éviter les erreurs

    if uploaded_file is not None:
        try:
            data_clush = load_data(uploaded_file)
            st.success("Le fichier Excel a été importé avec succès.")

            if st.sidebar.checkbox("Afficher un aperçu des données brutes"): # checkbox to show data menu
                st.subheader("Aperçu des données brutes")
                st.write("Aperçu des données :", data_clush.head())
            
# ============================
# 4) PCA (uniquement si données valides)
# ============================
            df_num = data_clush.select_dtypes(include=['number'])
            if df_num.empty:
                st.error("Aucune colonne numérique détectée dans le fichier.")
                st.stop()

            st.success("Colonnes numériques détectées :")
            pca = PCA(n_components=2)
            data_pca = pca.fit_transform(df_num)

            clustering=st.sidebar.selectbox("Merci de choisir le modéle à utiliser", ("KMeans", "Isolation Forest")) # selectbox for choosing clustering algorithm

            st.sidebar.write("Vous avez choisi le modéle :", clustering)

            if clustering == "KMeans":
                #
                st.subheader("Méthode du coude (Elbow Method)")
                # vérifier que data_clush n'est pas None et a au moins une colonne numérique
                df_num = data_clush.select_dtypes(include=['number'])

                if df_num.shape[1] < 1:
                    st.error("KMeans impossible : il faut au moins 1 colonne numérique.")
                else:
                    inertia=[]
                    k_range=range(1,20)
                    for k in k_range:
                        kmeans=KMeans(n_clusters=k)
                        kmeans.fit(df_num)
                        inertia.append(kmeans.inertia_)

                    st.success("le graphe de l'elbow method")
                        # tracer le graphe de l'elbow method
                    plt.figure(figsize=(10, 6))
                    plt.plot(k_range, inertia, marker='o')
                    plt.title("graphe de la méthode du coude (Elbow Method)")
                    plt.xlabel('Nombre de clusters k')
                    plt.ylabel('Count du model (Inertia)')
                    st.pyplot(plt)
                    st.write("Le graphe montre que l'inertie diminue avec l'augmentation du nombre de clusters, et le 'coude' dans le graphique peut aider à identifier le nombre optimal de clusters.")


                #
                st.sidebar.subheader("HYPERPARAMETRES KMEANS")
                # k_means=st.sidebar.slider("Nombre de clusters (k)", min_value=2, max_value=10, value=3, step=1) # slider for choosing number of clusters
                nombre_cluster=st.sidebar.number_input("Nombre de clusters (k)", min_value=1, max_value=10, value=2, step=1) # number input for choosing number of clusters


                # graphe_performance=st.sidebar.multiselect("Choisir le graphe de performance", ("Elbow Method", "Silhouette Score")) # selectbox for choosing performance graph

                if st.sidebar.button("Prediction", key='cluster_kmeans'):
                    st.success("Resultat prediction k-means")

                    # Initialisation modele
                    model_kmeans=KMeans(
                        n_clusters=nombre_cluster)
                    
                    # Fitting the model
                    model_kmeans.fit(data_clush) 

                    # predicting the clusters
                    clusters_kmeans = model_kmeans.labels_


                    # ajouter la colonne des cluster à la dataframe
                    data_kmeans=data_clush.copy()
                    data_kmeans['cluster'] = model_kmeans.labels_
                    st.write("BASE DE DONNEE DONNEE AVEC LA COLONNE DES CLUSTER INSEREE:", data_kmeans.head())


                    # afficher graphe avec plotly
                    fig1 = px.scatter(data_pca, x=data_pca[:, 0], y=data_pca[:, 1], color=model_kmeans.labels_.astype(str),
                    title='Representation graphique des clusters avec méthode k-means avec analyse en composant principal',
                    labels={'x': 'PCA COMPONENT 0', "y": 'PCA COMPONENT 1'},
                    width=1800, height=400                                                     
                    )
                    st.plotly_chart(fig1)


            if clustering == "Isolation Forest":
                st.sidebar.subheader("HYPERPARAMETRES ISOLATION FOREST")
                Valeur_contamination=st.sidebar.slider("Contamination Rate", min_value=0.01, max_value=0.1, value=0.01, step=0.01) # slider for choosing contamination rate

                if st.sidebar.button("Prediction", key='isolation_forest'):
                    st.success("Resultat prediction avec Isolation Forest")

                    # Initialisation modele
                    model_if = IsolationForest(contamination=Valeur_contamination, random_state=42)
                    
                    # Fitting the model
                    model_if.fit(data_clush)

                    # ajout des anomalies à la dataframe
                    data_if=data_clush.copy()
                    data_if['Anomaly'] = model_if.predict(data_clush)
                    st.write("Base de donnée avec colonne des anomalie (1: sain, -1: pollué):", data_if.head())

                    # predicting the anomalies
                    anomalies = model_if.predict(data_clush)
                    
                    #tracer le graphique des anomalies avec les PCA components
                    fig2 = px.scatter(data_pca, x=data_pca[:, 0], y=data_pca[:, 1], color=model_if.predict(data_clush).astype(str),
                    title='Scatterplot des deux classes(pollué=-1, non pollué=1)',
                    labels={'x': 'PCA COMPONENT 0', "y": 'PCA COMPONENT 1'},
                    width=1200, height=600                                                     
                    )

                    st.plotly_chart(fig2)


        except Exception as e:
            st.error(f"Erreur lors de la lecture du fichier Excel : {e}")
            st.stop()

    else:
        st.info("Veuillez importer un fichier Excel pour afficher un aperçu.")
        st.stop()



        

if __name__ == "__main__":
    main()

