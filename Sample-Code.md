# System Flow   
**1. Hybrid Filtering**   
![system flow](https://user-images.githubusercontent.com/81917271/167784350-a012c502-dc0b-4e8f-8e92-bd48d39b319a.PNG)

**2. TF-IDF**
![image](https://user-images.githubusercontent.com/79246888/169736668-a855af03-bcaf-4969-9f1a-f361af35781f.png)


## 1. Data Crawling
Only Chrome version 92 and previous gachon subject Search version is supported.    
Crawl year, semester, subject etc from gachon university homepage.    
You should change the path of chromedriver to your own on the first line of the code.
  
    driver = webdriver.Chrome('C:/Users/USer/chromedriver_win32/chromedriver.exe')
    driver.get('http://sg.gachon.ac.kr/main?attribute=timeTable&gbn=P&lang=ko%27%27')
    driver.maximize_window()

    select = Select(driver.find_element_by_id('year'))
    select.select_by_value('2020')
    select = Select(driver.find_element_by_id('hakgi'))
    select.select_by_value('20')
    select = Select(driver.find_element_by_id('p_isu_cd'))
    select.select_by_value('1')

    ddelement = Select(driver.find_element_by_id('p_univ_cd'))
    ddelement.select_by_visible_text('IT융합대학')
    ddelement = Select(driver.find_element_by_id('p_maj_cd'))
    ddelement.select_by_visible_text('AI·소프트웨어학부(소프트웨어전공)')
    button = driver.find_element_by_css_selector('button').click()

    GU_dict = {'outline':[],
               'goal' : []
                }

    for i in range(0,999):
        plan = driver.find_elements_by_css_selector('.xi-paper')[i].click()
        driver.switch_to_window(driver.window_handles[-1])
        table = driver.find_elements_by_class_name('tbl-view')[2]
        tbody = table.find_element_by_tag_name("tbody")
        rows = tbody.find_element_by_tag_name("tr")
        body= rows.find_element_by_tag_name("td")
        GU_dict['outline'].append(body.text)
        table = driver.find_elements_by_class_name('tbl-view')[3]
        tbody = table.find_element_by_tag_name("tbody")
        rows = tbody.find_element_by_tag_name("tr")
        body= rows.find_element_by_tag_name("td")
        GU_dict['goal'].append(body.text)
        driver.close()
        driver.switch_to.window(driver.window_handles[0])

    test = pd.DataFrame.from_dict(GU_dict)
    test.tail()

## 2. Hybrid Filtering
### 2-1. Predict Grade
I referred to the SKT recommendation system education lecture materials.   
Each professor's rating was predicted using MatrixFactorization with the ratings of students who took each professor before.

    class MatrixFactorization():
        def __init__(self, R, k, learning_rate, reg_param, epochs, verbose=False):
            self._R = R
            self._num_users, self._num_items = R.shape
            self._k = k
            self._learning_rate = learning_rate
            self._reg_param = reg_param
            self._epochs = epochs
            self._verbose = verbose

        def fit(self):
            self._P = np.random.normal(size=(self._num_users, self._k))
            self._Q = np.random.normal(size=(self._num_items, self._k))
            self._b_P = np.zeros(self._num_users)
            self._b_Q = np.zeros(self._num_items)
            self._b = np.mean(self._R[np.where(self._R != 0)])
            self._training_process = []
            for epoch in range(self._epochs):
                xi, yi = self._R.nonzero()
                for i, j in zip(xi, yi):
                    self.gradient_descent(i, j, self._R[i, j])
                cost = self.cost()
                self._training_process.append((epoch, cost))
            if self._verbose == True and ((epoch + 1) % 10 == 0):
                print("Iteration: %d ; cost = %.4f" % (epoch + 1, cost))

        def cost(self):
            xi, yi = self._R.nonzero()
            cost = 0
            for x, y in zip(xi, yi):
                cost += pow(self._R[x, y] - self.get_prediction(x, y), 2)
            return np.sqrt(cost / len(xi))

        def gradient(self, error, i, j):
            dp = (error * self._Q[j, :]) - (self._reg_param * self._P[i, :])
            dq = (error * self._P[i, :]) - (self._reg_param * self._Q[j, :])
            return dp, dq

        def gradient_descent(self, i, j, rating):
            prediction = self.get_prediction(i, j)
            error = rating - prediction
            self._b_P[i] += self._learning_rate * (error - self._reg_param * self._b_P[i])
            self._b_Q[j] += self._learning_rate * (error - self._reg_param * self._b_Q[j])
            dp, dq = self.gradient(error, i, j)
            self._P[i, :] += self._learning_rate * dp
            self._Q[j, :] += self._learning_rate * dq

        def get_prediction(self, i, j):
            return self._b + self._b_P[i] + self._b_Q[j] + self._P[i, :].dot(self._Q[j, :].T)

        def get_complete_matrix(self):
            return self._b + self._b_P[:, np.newaxis] + self._b_Q[np.newaxis:, ] + self._P.dot(self._Q.T)

     factorizer = MatrixFactorization(R, k=3, learning_rate=0.01, reg_param=0.01, epochs=1000, verbose=False)
     factorizer.fit()
     result = factorizer.get_complete_matrix()

### 2-2. Find Associations
We find a correlation by applying FP-growth to data applied with MatrixFactorization and Stochastic gradient descent.     
For example, a person who gives 40 points to a particular professor discovers the same characteristics as another particular professor giving 20 points.

    sgd_np = sgd_df.to_numpy()
    te = TransactionEncoder()
    te_ary = te.fit(sgd_np).transform(sgd_np)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    fp = fpgrowth(df, min_support=0.2, use_colnames=True)
    result_fp = pd.DataFrame(fp)

### 2-3. Recommendation
Recommend using students' past lecture records. **Final** Dataframe is the list of recommendation.

    final = pd.concat([final, lecture[lecture['교수성명'].str.contains(fav_pro)]])
    for pro in recommend['교수성명']:
        for prof in lecture['교수성명']:
            if pro == prof and count != num_prolec:
                final = pd.concat([final, lecture[lecture['교수성명'].str.contains(prof)]])
                count = count + 1
                continue

    final.drop_duplicates(['교과명'], keep='first', inplace=True, ignore_index=False)
    for lec1 in final['교과명']:
        for lec2 in lecture['교과명']:
            if lec1 == lec2:
                lecture = lecture[~lecture['교과명'].str.contains(lec1, na=False, case=False)]

    lecture = lecture.sort_values(by=['점수'], axis=0, ascending=False)
    lecture.drop_duplicates(['교과명'], keep='first', inplace=True, ignore_index=False)
    final = pd.concat([final, lecture])
    final.drop(['점수'], axis=1, inplace=True)
    return final

## 3. Recommend New 
Recommend a new professor or a new lecture. **new_result** Dataframe is the list of recommendation.

    new = pd.DataFrame()
    new_lec = pd.DataFrame()
    new_all = pd.concat([prev, past])
    prev['ver'] = 'old'
    SW['ver'] = 'new'
    id_dropped = set(prev['학수번호']) - set(SW['학수번호'])
    id_added = set(SW['학수번호']) - set(prev['학수번호'])
    for lec_num1 in id_added:
        for lec_num2 in SW['학수번호']:
            if lec_num1 == lec_num2:
                condition = (SW.학수번호 == lec_num2)
                new = pd.concat([new, SW[condition]])

    new = new.drop_duplicates(['교과명', '교수성명'])
    lec_name = new[new['교과명'] == '졸업작품2'].index
    new.drop(lec_name, inplace=True)
    new_cp = new.copy()
    for prof1 in new['교수성명']:
        for prof2 in prev['교수성명']:
            if prof1 == prof2:
                new_lec = pd.concat([new_lec, new[new['교수성명'].str.contains(prof2)]])
                new_lec = new_lec.drop_duplicates(['교과명', '교수성명'])
                new = new[~new['교수성명'].str.contains(prof2, na=False, case=False)]

    for prof1 in new_cp['교수성명']:
        for prof2 in past['교수성명']:
            if prof1 == prof2:
                new_cp = new_cp[~new_cp['교수성명'].str.contains(prof2, na=False, case=False)]

    for prof1 in new_cp['교수성명']:
        for prof2 in prev['교수성명']:
            if prof1 == prof2:
                new_cp = new_cp[~new_cp['교수성명'].str.contains(prof2, na=False, case=False)]

    new_lec.drop(['ver'], axis=1, inplace=True)
    new_lec.drop(['점수'], axis=1, inplace=True)
    new.drop(['ver'], axis=1, inplace=True)
    new_cp.drop(['ver'], axis=1, inplace=True)
    new_cp.drop(['점수'], axis=1, inplace=True)
    condition = (new_cp.수강학년 == year)
    condition2 = (new_lec.수강학년 == year)
    print()
    print('이번 학기에 수강하실 수 있는 강의 중 새로 개설된 강의입니다.')
    if new_cp[condition].empty == True:
        print('새로 오신 교수님이 맡은 강의가 없습니다.')

    print()
    if new_lec[condition2].empty == True:
        print('새로 개설된 강의가 없습니다.')
    
    new_result=pd.concat([new_cp[condition],new_lec[condition2]])
    return new_result

## 4. Keyword Extraction
We downloaded the Excel file released by the school. Then, We added 'lecture overview' and 'lecture goals' from syllabus of each lecture and edited it into a csv file. We did a morpheme analysis and counted the number of appearances of each word.

### 4-1. Get Data From CSV
This function returns the corresponding lecture 'lecture outline' and 'lecture objective' in the csv file.
```
def getFromCSV(k):
    outline = csv['outline']
    outline = outline.values.tolist()

    goal = csv['goal']
    goal = goal.values.tolist()

    outlineNgoal = outline[k] + goal[k]
    
    return outlineNgoal
```

### 4-2. CountNoun 
This function counts the frequency of appearance of nouns and store the words and number of times in the result.
```
def countNoun(k, input):
    komoran = Komoran()
    noun = komoran.nouns(input)

    for i, v in enumerate(noun):
        if len(v) < 2:
            noun.pop(i)

    result = ''
    count = Counter(noun)

    noun_list = count.most_common(100)
    for v in noun_list:
        if v[1] < 2:
            continue
        else:
            result += v[0] + ', ' + str(v[1]) + '/'

    csv.iat[k, 10] = result
    csv.to_csv('2020_1_교양_키워드.csv', index=False, encoding='euc-kr')
```

## 5. TF-IDF
TF-IDF stands for 'Term Frequency-Inverse Document Frequency' and is a method of weighting the importance of each word using the frequency of words and the frequency of reverse documents. TF-IDF judges that words that frequently appear in all documents are of low importance, and words that frequently appear in specific documents are of high importance.    

Applying this to our topic, we judge that the word that appears a lot on all the syllabus is not an important word for that lecture. Therefore, we performed the task of picking keywords for each lecture using TF-IDF.


### 5-1. Csv to DataFrame    
All subject names must be taken in a list form from the csv file. -> **course_name_list**    

Keywords for all subjects should be combined into a single list. (But, remove the same keyword) -> **keyword_Word**     

Make dataframe with 'subject name list' and 'keyword list'. (Row: Subject Name List, Column: Keyword List) -> **dataFrame**

Write the number of keywords appearing in each subject in the data frame.
![](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/5df73fda-4d3c-48dd-b0b0-8b3d9d7f2d43/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20220511%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20220511T081721Z&X-Amz-Expires=86400&X-Amz-Signature=a9ee6c2319a0ff96d99bfa28eee966e160cb0e6ccab54a2bc6638d28526e9406&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22&x-id=GetObject)

Then, fill the empty compartment with zero to calculate cosine similarity.
![](https://s3.us-west-2.amazonaws.com/secure.notion-static.com/05a7f3be-6ff8-417f-8051-abeda0ece9dd/Untitled.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Content-Sha256=UNSIGNED-PAYLOAD&X-Amz-Credential=AKIAT73L2G45EIPT3X45%2F20220511%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20220511T081934Z&X-Amz-Expires=86400&X-Amz-Signature=8b4da81026d1173654087aff5f66c10e731589d7b0e1db349bacd24a7bffa2f3&X-Amz-SignedHeaders=host&response-content-disposition=filename%20%3D%22Untitled.png%22&x-id=GetObject)

Dataframe filled in all the blanks were saved as csv file.


### 5-2. Make Cosine Matrix    
The cosine similarity is calculated using the dataFrame, which is the return value of csv_to_dataFrame().

The result value was also expressed in a dataframe and saved as a new csv file.

The cosine similarity is calculated through the completed dataframe and stored as a csv file.

```
def make_cosine_matrix(dataFrame):
    cosine_matrix = cosine_similarity(dataFrame, dataFrame)
    cosine_matrix_df = pd.DataFrame(cosine_matrix)
    cosine_matrix_df.to_csv('cosine_교양.csv', index=True, encoding='euc-kr')

    return cosine_matrix
```

### 5-3. Get Recommendations    
The 'lecture name' entered by the user and the 'Cosine Similarity Dataframe' calculated earlier are received as parameter values.

The similarity between the lecture entered by the user and all other lectures is taken from the 'Cosine Similarity dataframe' and sorted.

The results were implemented to display only the top 5, including the area of the recommended lecture, lecture number, lecture name, and professor's name.
```
def get_recommendations(course, cosine_matrix):
    
    course_to_index = dict(zip(csv['교과명'], csv.index))
    idx = course_to_index[course]

    sim_scores = list(enumerate(cosine_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]

    course_indices = [idx[0] for idx in sim_scores]
    courseList = csv['교과명'].iloc[course_indices].values.tolist()
    numList = csv['학수번호'].iloc[course_indices].values.tolist()
    areaList = csv['영역'].iloc[course_indices].values.tolist()
    proList = csv['교수성명'].iloc[course_indices].values.tolist()

    result = pd.DataFrame({"영역": areaList, "학수번호": numList, "교과명": courseList, "교수성명": proList},
                          index=["1", "2", "3", "4", "5"])
    result.reset_index(drop=True)

    return result
```