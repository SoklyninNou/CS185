= Failure to Fitting to Expert
== Non-Markovian Behaviors
In the context of an expert, the Markov assumption may not hold. For example, consider an expert who is driving a car. The expert's actions may depend on their previous experiences, such as how they handled similar situations in the past. This means that the expert's behavior may not be fully captured by the current state alone.

There are squence models, such as LLM, that take into account the history of past actions and states.

== History in Policy
When implementing history, we can use it to better fit the model into the expert's behavior.

But, adding history could also make the model perform poorly, as it may lead to over fitting. History could also exacerabate distibutional shift as mistakes from past actions is still being accounted for in the current action eventhough it might have been fixed.
- *Full Information:* It could also make the modal confusion the causes of certain actions. For example, the model is more attentive to the brake indicator light.
- *Incomplete Information*: This allows the model to focus on the important aspects of the history that are relevant to the current state. For example, the model might focus on the pedestrian crossing the street rather than the brake indicator light.

DAgger is a method that can be used to mitigate the issues of distributional shift by incorporating expert feedback during training, which fixes the issue of history compounding errors.

= Multi-Modal Behaviors
In many scenarios, an expert may exhibit multi-modal behaviors, meaning that there are multiple valid actions that can be taken in a given state. For example, when approaching a tree, an expert driver may choose to go left or right around the tree, but averaging these actions would result in a collision.

One naive solution is to decretize the continouos action space into bins and treat it as a classification problem. However, this approach can lead to an exponential increase in the number of classes as the dimensionality of the action space increases, making it impractical for high-dimensional action spaces. The solution to this is to decretize one dimension at a time in sequence rather than independently. This is called *Autoregressive Discretization*

== Expressing Continouos Distributions
In autoregressive discretization, we model the joint distribution of actions as a product of conditional distributions. The process is as follows:
1. Decompose the action vector into its components, e.g., for a 2D action space, we have $a = (a_1, a_2)$.
2. Model the first component $a_1$ using a categorical distribution over its discretized bins.
3. Model the second component $a_2$ conditioned on the first component $a_1$ using another categorical distribution over its discretized bins.

== Flow Matching & Diffusion Models
*Flow Matching* is a modern version of diffusion. Diffusion models are use to generate continouos data such as images, audio, and video. The idea is to gradually add noise to the data until it becomes pure noise, and then learn to reverse this process to generate new data samples.

#align(center)[#image("../images/flow_matching_overview.png", width: 100%)]

In flow matching, we learn a vector field that describes how to transform the noisy data back into the original data. This is done by training a neural network to predict the direction and magnitude of the transformation at each point in the noisy data space. One detail in training is that $x_0$ is sampled at random. The model then interpolates between $x_0$ and $x_1$ with a straight line. This means that there could be overlap in the paths taken by different $x_0$. This could make the intermediate point ambiguous as they could belong to multiple $x_1$. But, the close the intermediate point is to $x_1$, the less ambiguous it is.



