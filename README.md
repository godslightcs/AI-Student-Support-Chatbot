# AI Student Support Chatbot

## Why I Made This

I created this project to explore how machine learning could be used to recognise common challenges that students face, such as exam stress, bullying, discrimination, loneliness and low confidence.

These are issues that can have a real impact on students both inside and outside of school. I wanted to see if I could build a chatbot that could identify these problems from a user's message and provide relevant support and advice.

The project also gave me the chance to learn more about machine learning, natural language processing and how AI systems can analyse text.


## How It Works

The chatbot is trained using a dataset of example student messages. Each message is labelled with a category such as:

* Exam Stress
* Bullying
* Discrimination
* Low Confidence
* Loneliness
* Friendship Problems
* Motivation
* Family Pressure
* Anxiety
* Academic Pressure
* Urgent Support

When a user enters a message, the program uses TF-IDF vectorisation to convert the text into numerical data that can be processed by a machine learning model. A Naive Bayes classifier then predicts which category the message is most likely to belong to.

Based on the prediction, the chatbot selects an appropriate response and suggestion from a JSON file. I also added special checks for urgent messages containing words related to self-harm or suicide so they can be handled separately from normal conversations.


## Features

* Machine learning text classification
* Confidence score for predictions
* Randomised responses and suggestions
* Responses stored separately in a JSON file
* Basic follow-up conversation support
* Urgent support detection
* Testing and evaluation system


## Results

The chatbot was tested using 20 messages that were not included in the training data.

Final Accuracy: 19/20 (95%)

Most incorrect predictions occurred when categories were closely related, such as anxiety and academic pressure.


## What I Learned

Through this project I learned:

* How machine learning models are trained using labelled data
* How TF-IDF converts text into numerical data
* How the quality of a dataset affects the accuracy of a model
* The importance of testing with unseen examples
* How to organise a larger Python project using CSV and JSON files

One thing I noticed during testing was that the chatbot's accuracy depended heavily on the examples it was trained on. Adding more relevant training data often improved its performance more than making changes elsewhere in the program.


## Future Improvements

If I continue developing this project, I would like to:

* Expand the training dataset with more examples
* Improve the chatbot's ability to handle follow-up conversations
* Add a graphical user interface
* Store anonymous usage statistics for testing purposes
* Experiment with more advanced machine learning models


## Technologies Used

* Python
* Pandas
* Scikit-learn
* JSON
* CSV
