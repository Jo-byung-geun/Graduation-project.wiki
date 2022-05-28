# Motivation    
    
![fsss](https://user-images.githubusercontent.com/81917271/167993890-afaf46fd-a2be-4e7f-9c5c-00012416aff7.png)    
* Due to COVID-19, we are taking classes through online lectures.

* Freshmen become difficult to make friends or seniors at school.

* They have difficulty in a lot of information because there are few people to get advice from.

* Especially, many people feel difficulty to register for lectures.

* Therefore, we think of a program that recommends lectures based on students' preferences.


# Key features
### 1. Recommendation for major courses
Users are given simple input what is school year, grade, preferred professor, unpreferred professor. Based on the input, it recommends a lecture that the user prefers among the lectures that the user should take.

### 2. Recommendation for new courses
The following three cases are recommended regardless of the user's preference. 

- If it's a lecture by a new professor

- If it's a new lecture

- If the name of the lecture has changed

### 3. Recommendation for liberal arts courses
When a user enters the name of a lecture that he or she has taken interestingly in the past, it recommends a lecture with a similar tendency.

# Data Info
* **Source** Crawling lecture information
* **Data Size** Recorded in the last three years, approximately 1,500 lecture information, 100 reviews
* **Feature** Academic number, lecture name, professor's name, grade etc
# API    
* ### hybrid_TFIDF.py    
    
  - The results from various recommendation methods are shown on the web through flask  
      
  **Used Library** - numpy, pandas, mlxtend, flask, sklearn    
    
  **MatrixFactorization class** - Use SGD Algorithm to predict unforeseen ratings.    
   
     
  **required_rec function** - It is a function that analyzes the relationship between each lecture using the FP-growth algorithm with a rating predicted through matrix factorization and recommends lectures that suit students' preferences.    
    
  * arguments
    SW : List of lectures    
    
    student_ID : Student number    
    
    track : your taking track    
    
    year : school year    
    
    fav_pro : Most preferred professor's name    
    
    hate_pro : The professor's name one wants to avoid the most    
    
  * Returns    
    
    final : List of recommended lectures    
    
  **new_rec function** - Among the classes that students can take, I recommend a newly opened lecture or a lecture taken by a new professor.
    
  * arguments        
    
    SW : List of lectures    
    
    prev : List of last year's lectures    
    
    past : List of lectures two years ago      
    
    year : school year    
    
  * Returns
    
    new_result : List of lectures by new or new professors    
    
  **csv_to_dataFrame function** - It is a function that reads the keyword csv file and converts it into a dataframe form. The dataframe is needed to calculate TFIDF.
    
  * Returns    
    
    dataFrame : A dataframe with a row as a Subject Name List and a column as a Keyword List
    
  **make_cosine_matrix function** - It is a function that calculates cosine similarity.
    
  * arguments    
    
    dataFrame : A dataframe with a row as a Subject Name List and a column as a Keyword List    
    
  * Returns
    
    cosine_matrix : A dataframe that calculated cosine similarity     
    
  **get_recommendations function** - Find a lecture that is similar to the user entered lecture in the dataframe calculated the cosine similarity and recommend the lecture to user. 
    
  * arguments    
    
    course : Lecture name that user entered
    
    cosine_matrix : A dataframe that calculated cosine similarity
    
  * Returns
    
    result : A dataframe that the 5 most similar lectures
    
* ### crawling.py    
    
  - Crawls data from the Gachon school website    
    
  **Used Library** - selenium, pandas    
   
* ### keyword.py    
    
  - Make keywords for each lecture
    
  **Used Library** - pandas, Counter, Komoran    
     