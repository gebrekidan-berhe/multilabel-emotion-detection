# Error analysis — TF-IDF + Logistic Regression

434 of 549 test texts (79%) have at least one wrong label.

| Emotion | False positives | False negatives |
|---|---:|---:|
| anger | 53 | 42 |
| fear | 90 | 105 |
| joy | 85 | 74 |
| sadness | 81 | 76 |
| surprise | 104 | 47 |

## Random sample of misclassified texts

| Text | Gold | Predicted |
|---|---|---|
| He saw blood and said,  "Mommy! | fear, sadness, surprise | joy, surprise |
| Murder is the better word. | anger, fear, sadness, surprise | fear, sadness |
| I stomped my foot in anger. | anger | anger, fear |
| No sidewalk, just a simple two way, single lane street with crazy traffic going either direction. | fear | surprise |
| Obviously there was no body, but what they did find was quite surprising. | surprise | anger, fear, sadness, surprise |
| Shitty situation, dont protect yourself with guns unless shots have already been fired. | anger, fear | fear, joy |
| He stops, scribbling down my number all quick, takes my hand-OMG, it was like I stuck my hand in a socket... electric!!! | fear, joy, surprise | fear |
| It was deleted without any human interaction. | anger, surprise | fear, sadness, surprise |
| I felt for it, but ended up having to open my eyes to actually find it. | fear, surprise | joy |
| Me nude on facebook, already two comments. | fear, surprise | anger, fear, surprise |
| TL:DR The love of my life tried to kill me, I killed her first. | anger, fear, sadness, surprise | fear, joy, sadness |
| I pulled a shard of bone out of my mouth. | fear | fear, surprise |
