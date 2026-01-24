= Supervised Learning
In traditional supervised learning, we have a dataset of input-output pairs and we want to learn a function that maps inputs to outputs. This is often done using techniques like regression or classification.

We then use maximum likelihood estimation (MLE) to find the parameters of our model that maximize the likelihood of the observed data.

$
theta^* = arg max_theta sum_(i=1)^N log p(y_i | x_i, theta)
$
Where:
- $theta$ are the model parameters
- $x_i$ are the inputs
- $y_i$ are the outputs
- $N$ is the number of data points

In the context of behavior learning, the inputs could be states of the environment and the outputs could be actions taken by an expert. This means that we observe an image, take an action, and get another observation.

We will denote $o_t$ as the observation at time $t$, $a_t$ as the action taken at time $t$, and $s_t$ as the state at time $t$. If the states are well defined, we can use them directly. However, in many cases, we only have access to observations.

We can represent the relationship between observations, actions, and states as a Bayesian network:
#align(center, image("../images/partially-observed-bayes.png"))
The Markov property states that the future is independent of the past given the present.

In the speacial case where we have access to the states, we can model the probability of actions given states as:
#align(center, image("../images/fully-observed-bayes.png"))

To train a policy, we usually have a *Demonstration Trajectory* to show the expert behavior, with becomes the data for supervised learning. This is then fed into the MLE framework to learn the policy.

== Behaviorial Cloning
Behavioral Cloning is a specific application of supervised learning where we aim to learn a policy that mimics the behavior of an expert. The policy is represented as $pi_theta(a_t | s_t)$, which gives the probability of taking action $a_t$ given state $s_t$. The process is as follows:
1. Collect demonstration trajectories from an expert.
2. Run supervised learning, such as MLE, on this data with a neural network.

This means we will feed our observation into an encoder to get a state representation, then use an action distribution parameter.

If we have discrete actions, such as tokens in language models, we can use a categorical distribution such as softmax. For continuous actions, such as driving a car, we can use a multivariate Gaussian distribution.

=== Does Behaviorial Cloning Work?
Behavioral Cloning can work well in practice, especially when the expert demonstrations cover a wide range of scenarios. However, it has some limitations such as when the machine might encounter a state that was not present in the training data, leading to poor performance.

In a theoritical sense Behaviorial Cloning suffers from compounding errors, where small mistakes can lead to larger deviations from the expert behavior over time. This is because the model is only trained on the states visited by the expert, and not on the states it might visit due to its own mistakes.

Behaviorial Cloning could work when there is a work around. For example, in Nvidia's autonomous driving, they install three cameras. The right camera is more bias towards the left side of the road, and the left camera is more bias towards the right side of the road. This way, the model can learn to recover from small deviations. At test time, only the center camera is used.

This shows that Behavioral Cloning is not guaranteed to work because i.i.d data is not guaranteed in sequential decision making problems. We can address this by changing the algorithm, DAgger, use powerful models, be smart about how we collect (and augment) our data, use multi-task learning.

The main takeaway is that Behavioral Cloning theoritically doesn't work, but in practice it can work with the right techniques. This shows that theory is a good guide to get an intuition and the worst case scenario. But in practice, we rarely encounter the worst case scenario.

== Distributional Shift
In training, we have our training data from $p_theta (y bar x)$ on $x tilde p_theta (y bar x)$ and at test time, we have $x tilde p_theta (y bar x)$. If these two distributions are different, we have a distributional shift. Analogous to studying for a test on math, but the test is on literature.

In Behavioral Cloning, this distributional shift can occur when the model makes a mistake and ends up in a state that was not present in the training data.

== Quantifying Errors
We can quantify the errors in Behavioral Cloning as follows:\

Assume the data produced by a good policy $pi^* (s_t)$\
We can quantify mistakes using:
$
c(s_t, a_t) = cases(
  0 "if" a_t = pi^* (s_t),
  1 "otherwise")
$

The expected number of mistakes over a horizon of $H$ steps is:
$
E[c(s_t, a_t)] = sum_(a_t)^H pi(a_t bar s_t) c(s_t, a_t) = pi(a_t != pi^* (s_t))
$
This means the the expected number of mistakes is the same as the probability of the action not being equal to the expert action.

If we assume that the probability of making a mistake at each step is bounded by $epsilon$, we have:
$
E[sum_(t=1)^H c(s_t, a_t)] <= O(epsilon H^2)
$

A more general analysis assumes no distribution shift on the training data:
$
  EE_(s_t tilde p_"train"(s_t))[pi(a_t != pi^* (s_t))] <= epsilon
$
This means if we sample a state from the training distribution, we are unlikely to make a mistake.

A usefule property is: 
$
  p_pi_theta (s_t) = (1 - epsilon)^t p_"train"(s_t) + (1 - (1 - epsilon)^t) p_"mistake"(s_t)
$
This means that the distribution of states visited by the learned policy is a mixture of the training distribution and the mistake distribution.

We can use *Total Variation Divergence* to measure the difference between two distributions:
$
  D_"TV" (p, q) = 1/2 sum_x |p(x) - q(x)| <= 1
$
Using this, we can bound the difference between the state distributions:
$
  D_"TV" (p_pi_theta (s_t), p_"train"(s_t)) = 1/2 sum_x |p(x) - q(x)| <= (1 - (1 - epsilon)^t) <=  epsilon t
$

This pessimetic view assumes that the model is unable to recover from the mistakes it makes. In practice, models can often recover from mistakes, leading to better performance than the theoretical bounds suggest.

*Paradox:* imitation learning can work better if the data has more mistakes (and recoveries)

== Dataset Aggregation (DAgger)
To address the distributional shift problem in Behavioral Cloning, we can use a technique called Dataset Aggregation (DAgger). The main idea is to iteratively collect data from the learned policy and query the expert for the correct actions in those states.

The DAgger algorithm works as follows:
1. Initialize the policy $pi_1$ using Behavioral Cloning on the initial dataset $D_0$.
2. Run the policy $pi_i$ to collect a new dataset $D_i$ of states visited by the policy.
3. Query the expert for the correct actions in the states collected in $D_i$.
4. Aggregate the new dataset with the previous datasets: $D arrow.l.long D_0 union D_1 union ... union D_i$.

The probelm with DAgger is that it requires access to the expert during training, which may not always be feasible. A common variant of DAgger is:
1. train a policy from human data
2. let the policy run and collect data
3. ask the human to _takeover_ at some time step t
4. store all (0_t, u_t) examples from human interventions
Conventionally, the time step t is chosen by solely by the human's instinct. Humans are more likely to intervene when the policy is performing about to make a mistake, which might be a considerably different distribution from the states visited by the policy.
