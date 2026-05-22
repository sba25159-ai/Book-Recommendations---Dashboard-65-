import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide")
st.markdown("<h1 style='font-size: 40px;'>Book Recommendations</h1>", unsafe_allow_html=True)


# Assignment header ----------------------------------------------------------------------------------------------------------

col1, col2 = st.columns([3, 1])
with col2:
    st.markdown("""
    <div style="text-align: right; font-size: 14px; color: #000;">
        <strong>Integrated CA2 - Data Visualisation Techniques - Machine Learning for Business</strong><br>
        Interactive Dashboard<br>
        ID: sba25159
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")  # Line

# background color--------------------------------------------------------------------------------------------------------------

st.markdown("<style>.stApp { background-color: #E9E5CD; }</style>", unsafe_allow_html=True)

# tags----------------------------------------------------------------------------------------------------------------

def filter_tags(tags_string):
    # non needed tags
    excluded = ['to-read', 'currently-reading', 'favorites', 'owned', 'kindle', 'ebook', 'audiobook', 'library', 'default']
    
    if not tags_string:
        return ''
    
    tags = tags_string.split()
    filtered = [tag for tag in tags if tag.lower() not in excluded]
    return ' '.join(filtered)

# data------------------------------------------------------------------------------------------------------------------

@st.cache_data
def load_data():
    books = pd.read_csv('books.csv')
    ratings = pd.read_csv('ratings.csv')
    book_tags = pd.read_csv('book_tags.csv')
    tags = pd.read_csv('tags.csv')
    
    # limit to 2000 books
    top_books = ratings.groupby('book_id').size().sort_values(ascending=False).head(2000).index
    books = books[books['book_id'].isin(top_books)].reset_index(drop=True)
    
    tags_merge = book_tags.merge(tags, on='tag_id')
    book_tags_agg = tags_merge.groupby("goodreads_book_id")["tag_name"].apply(lambda x: " ".join(x)).reset_index()
    book_tags_agg.rename(columns={"tag_name": "all_tags"}, inplace=True)
    
    books = books.merge(book_tags_agg, on='goodreads_book_id', how='left')
    books['all_tags'] = books['all_tags'].fillna('')
    books['all_tags'] = books['all_tags'].apply(filter_tags)
    books["content"] = books["authors"] + " " + books["all_tags"] # for TF-IDF
    
    return books, ratings

data_load_state = st.text('Loading data...')
books, ratings = load_data()
data_load_state.text('Done! (using st.cache_data)')

# Model recomendation----------------------------------------------------------------------------------------------------

@st.cache_data
def prepare_model(books_df):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(books_df["content"])
    content_sim = cosine_similarity(tfidf_matrix)
    book_idx = pd.Series(books_df.index, index=books_df["title"]).drop_duplicates()
    return content_sim, book_idx

content_sim, book_idx = prepare_model(books)

def get_recommendations(title, top_n):
    idx = book_idx[title]
# Some books have duplicate titles, so this take the first match
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]
    
    sim_scores = list(enumerate(content_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    
    book_indices = [i[0] for i in sim_scores]
    return books.iloc[book_indices]

# sliders---------------------------------------------------------------------------------------------------------------------------

st.subheader('Select a book')
top_books = ratings.groupby('book_id').size().sort_values(ascending=False).head(500).index
popular_books = books[books['book_id'].isin(top_books)]['title'].sort_values()

selected_book = st.selectbox('🔎︎ Choose a book:', popular_books)

# Interactive controls
col1, col2 = st.columns(2)
with col1:
    num_recommendations = st.slider('Number of recommendations:', 5, 20, 10)
with col2:
    min_rating = st.slider('Minimum rating:', 0.0, 5.0, 3.0, 0.5)

# select book--------------------------------------------------------------------------------------------------------------------

st.subheader('You selected: %s' % selected_book)
book_data = books[books['title'] == selected_book].iloc[0]

col1, col2 = st.columns([1, 3])
with col1:
    st.image(book_data['image_url'], width=160)
with col2:
    st.write('**Author:**', book_data['authors'])
    st.write('**Rating:**', book_data['average_rating'])
    st.write('**Nº of Ratings:**', book_data['ratings_count'])
    if pd.notna(book_data['original_publication_year']):
        st.write('**Published:**', int(book_data['original_publication_year']))

# Recomendation results---------------------------------------------------------------------------------------------------------------------

st.subheader('Recommended books')

# Get recommendations
recommendations = get_recommendations(selected_book, num_recommendations)
recommendations = recommendations[recommendations['average_rating'] >= min_rating]

# Display in grid (5 columns per row)
books_per_row = 5
num_books = len(recommendations)

for row_start in range(0, num_books, books_per_row):
    cols = st.columns(books_per_row)
    
    for col_idx in range(books_per_row):
        book_idx = row_start + col_idx
        
        if book_idx < num_books:
            book = recommendations.iloc[book_idx]
            with cols[col_idx]:
                st.image(book['image_url'], width=100)
                st.write('**%d. %s**' % (book_idx+1, book['title']))
                st.write(book['authors'])
                st.write('★ %.2f' % book['average_rating'])

st.write("")
st.divider()

# visuals------------------------------------------------------------------------------------------------------------------------

st.subheader('Analysis')


# dynamic, popularity and ratings-----------------------------------------------------------------------------------------------------------

col1, col2 = st.columns(2)

# Number of Ratings---------------------------------------------------------------------------------------------------------------------------

with col1:
    st.write('**Popularity (number of ratings)**')
    
    # Sort by ratings count descending (highest first)
    popularity_sorted = recommendations.sort_values('ratings_count', ascending=False).head(10)
    
    # Create dataframe with color column
    pop_df = pd.DataFrame({
     'title': popularity_sorted['title'].str[:40] + '...',  # Trunca títulos largos
     'count': popularity_sorted['ratings_count'].values
    }) 

    
    # Add color: orange for first (highest), teal for rest
    pop_df['color'] = ['#FF8A65'] + ['#26A69A'] * (len(pop_df) - 1)
    
    pop_df['count_text'] = (pop_df['count'] / 1000).round(0).astype(int).astype(str) + 'K'

    fig_pop = px.bar(
    pop_df,
    x='title',
    y='count',
    color='color',
    color_discrete_map='identity',
    text='count_text'
)

    fig_pop.update_traces(
    textposition='inside',
    textfont=dict(size=16, color='black')

)
    
    fig_pop.update_layout(
        font=dict(size=18),
        height=400,
        showlegend=False,
        plot_bgcolor='#E9E5CD',
        paper_bgcolor='#E9E5CD',
        xaxis_title='',
        yaxis_title='Number of ratings',
        xaxis={'tickangle': -45},
        margin=dict(l=20, r=20, t=20, b=100)
    )

    fig_pop.update_xaxes(
        title_font=dict(color='black', size=18),
        tickfont=dict(color='black', size=14)
    )
    fig_pop.update_yaxes(
        title_font=dict(color='black', size=18),
        tickfont=dict(color='black', size=16)
    )
    
    st.plotly_chart(fig_pop, use_container_width=True)

# Average Ratings-----------------------------------------------------------------------------------------------------------------------------------------------

with col2:
    st.write('**Average ratings**')
    
    # Sort by rating descending (highest first)
    ratings_sorted = recommendations.sort_values('average_rating', ascending=False).head(10)
    
    # Create dataframe with color column
    rat_df = pd.DataFrame({
     'title': ratings_sorted['title'].str[:40] + '...',  # Trunca títulos largos
     'rating': ratings_sorted['average_rating'].values
    })
    
    # Add color: orange for first (highest), teal for rest
    rat_df['color'] = ['#FF8A65'] + ['#26A69A'] * (len(rat_df) - 1)
    
    fig_rat = px.bar(
        rat_df,
        x='title',
        y='rating',
        color='color',
        color_discrete_map='identity'
    )
    
    fig_rat.update_traces(
    texttemplate='%{y:.2f}',
    textposition='inside', 
    textfont=dict(size=16, color='black')
)

    fig_rat.update_layout(
        font=dict(size=18),
        height=400,
        showlegend=False,
        plot_bgcolor='#E9E5CD',
        paper_bgcolor='#E9E5CD',
        xaxis_title='',
        yaxis_title='Rating',
        xaxis={'tickangle': -45},
        margin=dict(l=20, r=20, t=20, b=100)
    )

    fig_rat.update_xaxes(
        title_font=dict(color='black', size=18),
        tickfont=dict(color='black', size=14)
    )
    fig_rat.update_yaxes(
        title_font=dict(color='black', size=18),
        tickfont=dict(color='black', size=16)
    )
    
    st.plotly_chart(fig_rat, use_container_width=True)


# static visial Top Authors LOLLIPOP--------------------------------------------------------------------------------------------------------------

st.write('**Most popular authors in dataset (Written Books)**')

# Get top 10 authors sorted ascending (lowest to highest)
author_counts = books['authors'].value_counts().head(10).sort_values(ascending=True)

# Create figure
fig_authors = go.Figure()

# Add lines and circles for each author
for i, (author, count) in enumerate(author_counts.items()):
    color = '#FF8A65' if i == len(author_counts) - 1 else '#26A69A'  # Orange for highest, teal for rest
    
    # Line (stem)
    fig_authors.add_trace(go.Scatter(
        x=[0, count],
        y=[author, author],
        mode='lines',
        line=dict(color=color, width=6),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Circle (lollipop head)
    fig_authors.add_trace(go.Scatter(
        x=[count],
        y=[author],
        mode='markers+text',
        marker=dict(size=30, color=color),
        text=str(count),
        textposition='middle center',
        textfont=dict(size=12, color='black', family='Arial'),
        showlegend=False,
        hovertemplate='%{y}<br>Books: %{x}<extra></extra>'
    ))

fig_authors.update_layout(
    font=dict(size=18),
    height=500,
    plot_bgcolor='#E9E5CD',
    paper_bgcolor='#E9E5CD',
    xaxis_title='Number of books',
    yaxis_title='',
    xaxis=dict(gridcolor='lightgray', gridwidth=1, griddash='dot'),
    margin=dict(l=20, r=20, t=20, b=20)
)

fig_authors.update_xaxes(
    title_font=dict(color='black', size=18),
    tickfont=dict(color='black', size=16)
)
fig_authors.update_yaxes(
    title_font=dict(color='black', size=18),
    tickfont=dict(color='black', size=16)
)

st.plotly_chart(fig_authors, use_container_width=True)


# raw data -----------------------------------------------------------------------------------------------------------------------------


if st.checkbox('Show raw data'):
    st.subheader('Raw data')
    st.write(recommendations)