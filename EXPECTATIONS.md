# Expectations (written before running the experiments)

<!-- DRAFT: check these numbers and reasons, and rewrite them in your own words before the first commit. -->

Rando mGuessing and Majority class give around 51% on test. In Project one word embeddings didnt help because it only reached 52- 53 % accuracy.
ART needs world knowledge. 

## 1. Randomly initialized Transformer (roberta-base architecture): expected test accuracy 53%

125M paramters trained on 17k examples will overfit. I dont expect it to beat the baseling by a large margin, because there is not even pretrained word vectors.

## 2. Pretrained roberta-base, finetuned: expected test accuracy 65%

The Pretraining is now providing what we are lacking the most, which is the world knowledge.
This should have a noticable impact on the testing accuracy. 

## 3. Qwen3-8B, prompted: expected test accuracy 78%

Since LLMs are stronger at commonsense multiple choice and with some examples + debiasing we should be beating the 65% handily. 
Maybe the score will be improbably high since ART is opensource and used for training tough we dont know for sure.
