# Senior Data Scientist - Task

S.M.F. Sani, Hassan Hafez  
April 5, 2025

## Abstract

Welcome to our hiring process! This task is designed to gauge your skills in analyzing machine learning problems related to the digital advertising industry. First, we’ll give you an overview of how our business works. After that, there are some questions for you to ponder and research. Your task is to submit a comprehensive report summarizing your findings. If you have any questions along the way, feel free to reach out to us. We look forward to see your insights!

## 1 Business Overview

Our goal is to help businesses promote their products and services through effective advertising. We understand that advertising is a crucial avenue for reaching potential customers. Additionally, there are various platforms, such as mobile applications and websites, seeking revenue opportunities by displaying advertisements. This is where our role comes into play. We curate advertisements from different businesses and showcase them on the platforms of our partnering publishers.

The primary aim of our **Brain** team is to boost the company’s revenue by presenting tailored advertisements to users in a manner that aligns with their preferences. Our machine learning models play a crucial role in determining what content to display to each user, ensuring a personalized and engaging advertising experience.

## 2 Formalizing the Problem

In our system, each advertisement is referred to as a “creative.” We have a multitude of creatives denoted by $C = \{c_1, c_2, ..., c_{|C|}\}$, ranging from hundreds to thousands in number. These creatives represent the various content options we can suggest to users within our system. Moreover, each creative within our system is linked to a corresponding value denoted as $v_i$. This implies that if a user expresses interest or likes a particular creative, we stand to earn the associated value $v_i$ from the advertiser of that creative. For the sake of simplicity, in this exercise we consider that a user is interested in an advertisement if he clicks on it. When presenting a creative $i$, we use the Bernoulli random variable $Y_i$ to represent the event in which the user has clicked the ad (this is usually called the “conversion” of the ad in digital advertising). The gained reward is the random quantity computed as $v_i Y_i$.

Furthermore, our system is connected with numerous registered publishers, providing ample opportunities for advertising. Each location where an advertisement is displayed is termed a “zone” in our system, represented by the vector $\mathbf{z}$ containing pertinent zone information. In addition, our system engages with millions of users on a daily basis. Each user is denoted by $\mathbf{u}$ represented as a vector that encapsulates various user features. These features include, among others, historical interactions, which are embedded within the vector $\mathbf{u}$ for consideration in our analysis.

When a user with features $\mathbf{u}_t$, visits a zone with features $\mathbf{z}_t$ at a timestamp $t$, the goal is to select the creative $s_t$ such that the expected gained reward is maximized. More formally, we want to find a policy

$$
\pi(\mathbf{u}_t, \mathbf{z}_t) = s_t, \tag{1}
$$

such that the value $\mathbb{E}[v_{s_t}Y_{s_t} \mid \mathbf{u}_t, \mathbf{z}_t]$ is maximized.

## 3 Creative Selection Approaches

There are various approaches for selecting the appropriate creative, such as CVR estimation and multi-armed bandit.

1. In the CVR estimation approach, we initially calculate the probability of a user clicking a particular creative. The expected revenue for a creative $i$ is then calculated as the product of its value and this probability, i.e., $v_i * p(Y_i \mid \mathbf{u}, \mathbf{z})$. A straightforward strategy involves selecting the creative with the maximum expected revenue. As the conditional distribution $p(Y_i \mid \mathbf{u}, \mathbf{z})$ is unknown, the machine learning algorithms are used to estimate it.
2. On the other hand, the multi-armed bandit approach uses a constrained form of reinforcement learning problem where the agent’s interaction with the environment is limited to a single round. Here, each creative is treated as an action that the model could choose.

## 4 Challenges in Creative Recommendation

The creative recommendation problem comes with several challenges, some of the most significant ones include:

1. **Late Events:** Refers to the time elapsed between a user viewing a creative (impression time) and performing an action indicating interest, such as clicking it (event time).

   **Challenge:** The interval between impression and event time can be substantial (hours to days), making it challenging to determine whether the user is not interested in the creative or simply hasn’t expressed interest yet. This poses challenges regarding labels in the training dataset.

2. **Partial Feedback:** The difficulty in capturing user preferences as we can only observe feedback when a specific creative is suggested. There’s no information on what a user’s taste might have been if a different creative had been recommended.

   **Challenge:** Unlike fully observable cases where the correct answer is evident (e.g., MNIST classification), predicting user preferences in the absence of alternative suggestions is a significant challenge.

3. **Huge Imbalanced Data:** Datasets in digital advertising tasks are highly imbalanced, with only a small fraction of requests indicating user’s interest in the item compared to a large majority who do not.

   **Challenge:** Dealing with the imbalance, where the ratio of disliked to liked items is substantial. Additionally, the sheer volume of data makes it challenging to store all data for extended periods. Managing this huge imbalanced dataset is a critical challenge for the model.

## 5 Assignment

Your assignment comprises three distinct inquiries. The initial query pertains to the assessment of diverse deployed algorithms within the realm of digital advertising. The second challenge involves scrutinizing instances of over/under estimation in the predictions generated by an algorithm, with an emphasis on identifying the underlying reasons. Lastly, the third question delves into your proficiency in accurately estimating the value of advertisements based on data analysis. For simplicity, throughout all the questions, we will assume that all creatives have the same value for us (i.e. $v_i = v;\; \forall i \in \{1, \ldots, |C|\}$).

We anticipate that completing this task and addressing all subsequent questions will require no more than one day of your time. However, considering your potential busy schedule, we kindly request that you address the questions listed below within a week. Additionally, please document all of your responses, including any code and text, in a Jupyter notebook and forward it to us. Should you encounter any difficulties, please don’t hesitate to reach out to us.

The required data files for each section are attached.

[Figure 1: Traffic Ratio of each Algorithm in past 30 days.](<Tapsell-DS-Task (3).pdf#page=3>)

*The figure is available on page 3 of the source PDF. It plots the traffic ratios for Algorithm A and Algorithm B against day (0–29), under the title “Traffic of A and B.”*

### 5.1 A or B?

In this question, we will examine the results of an A/B test conducted on our digital advertising platform. Figure 1 illustrates the traffic share of each algorithm over the past 30 days in our system. The standard A/B testing procedure typically involves splitting the system’s traffic evenly, allocating 50% to each algorithm. However, due to practical (not performance-related) considerations, the traffic ratio between the two deployed algorithms has not been equal over the past 30 days; it has remained constant in each day.

The question at hand is centered around utilizing the available data to determine which algorithm is superior, and consequently, which one should be employed for the upcoming days. We can assume that any algorithm that has performed better in the past 30 days will continue to be superior moving forward. The pertinent data is provided in the file named “Q1.csv.” The file structure is organized as follows: the first column represents the data index, the second column denotes the creative index (each individual advertisement is referred to as a “creative” within our system), the third column specifies whether the creative has been selected by algorithm (A) or algorithm (B), the fourth column denotes the time (ranging from day 0 to day 29), and the last column indicates whether the user likes the creative (1) or not (0), signifying whether the creative was converted or not.

### 5.2 Why they Differ?

In this question, a dataset has been provided, available in the file “Q2.csv,” with the following structure: the first column represents the data index, the second column contains the index of the creative that was presented to the user (limited to two creatives in this instance), the third column indicates whether the creative converted or not, the subsequent column displays the impression time, and the last column includes the time of conversion if the creative indeed converts.

The scenario outlines that someone at the company decided, at time 6000, to train a model for learning the conversion rate of different creatives. The trained model yielded a conversion rate of 0.00357 for the first creative and 0.00446 for the second creative. However, upon analyzing the entire dataset, it is observed that the average expected conversion rate for the first creative is 0.00770, and for the second creative, it is 0.00750.

Your assignment entails investigating the data to discern the core reason for the disparity between the estimated conversion rates and their empirical counterparts.

### 5.3 Be as Accurate as Possible!

In this question, the digital advertising process was simulated for both algorithms A and B. Each algorithm received the same requests, and they selected the winning advertisement. Using a simulator, we collected data on whether the advertisement converted or not. For simplicity, we assume that the simulation accurately reflects the performance of the system in the real world. It’s important to note that we only have two creatives (advertisements) in this problem. The corresponding datasets are available in the files “Q3-Alg-A.csv” and “Q3-Alg-B.csv”. Please note that the algorithms have access to features of zone and user, which are not present in this dataset.

- Suppose you want to estimate the probability of conversion of each creative ($P(Y_i);\; i \in \{0, 1\}$). One way is to use the empirical distribution on the training dataset. Calculate the average conversion rate of each of the creatives in each of the datasets. Are the estimated conversion rates in these two datasets the same? Why is that so?
- Based on the provided data, please provide a precise quantitative analysis to determine the average conversion rate for each creative.
- Imagine a situation where we can see the outcomes of an exploratory algorithm. This algorithm suggests each creative (advertisement) with an equal probability of 0.5 for each request. In this context, what qualitative conclusions could be made about the conversion rates of the creatives in the dataset produced by this algorithm?

### 5.4 This part is optional!

In the optional concluding section of the evaluation, it’s worth recalling the explanation of two primary strategies for identifying suitable creatives: “cvr estimation” and modeling the problem using a “multi-armed bandit approach”. Explain the process of modeling a recommendation problem within the multi-armed bandit framework and discuss the pros and cons associated with choosing each approach for modeling the problem.
