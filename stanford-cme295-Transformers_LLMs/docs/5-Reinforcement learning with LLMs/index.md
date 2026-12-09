# Reinforcement Learning for LLMs

https://cameronrwolfe.substack.com/p/llm-rl

https://chatgpt.com/c/6acba816-3ee0-83eb-9b62-837e400b7c23

https://cameronrwolfe.substack.com/p/agentic-rl

Reinforcement learning (RL) has played a crucial role throughout the history of research on large language models (LLMs)
Many of the most pressing problems we are trying to solve _today—reasoning_, _knowledge work_, _agents_, _token
efficiency_, _reliability_,
and more are being addressed through RL.

In this overview, we will work up to the frontier of RL research by starting from first principles.

## General framework for RL

A formal structure for RL, outlining the learning objective used for RL training.

### Actions

> When running RL training, we have an <span style="color:red">**agent**</span> that, at every time step $t$ iteratively
> takes <span style="color:red">**actions $a_t$**</span> within some <span style="color:red">**environment**</span>;
 

### Policy

> The actions are predicted by a <span style="color:red">**policy**</span> <span style="color:red">**$\pi_{\Theta}$
**</span> (we can think of this as the agent’s brain)
> with parameters $\Theta$ (e.g., the policy is the LLM itself in the context of training an LLM).

Our policy can either be <u>deterministic</u> or <u>stochastic</u>, but for <span style="color:#FF0000">**LLMs**</span> we will assume the policy
is <span style="color:red">**stochastic**</span>.

Our stochastic policy $\pi_{\Theta}$ outputs a probability distribution over the set of possible actions,
and an action $a_t$ is sampled from this distribution.

The <span style="color:#FF0000">**policy**</span> is denoted as conditional probability $\pi_{\Theta}(a|s)=P(A=a_t|S=s_t)$

with $\sum_a\pi_{\Theta}(a|s)=1 \: \forall s$


> If the policy is our LLM, the action is the output of it, meaning the <span style="color:#FF0000">**next token**</span> $a_t$

> So the LLM is denoted by the probability of generating one token (over the output distribution), given the prompt and the sequence of tokens
> generated in the previous steps 

$$ \pi_{\Theta}(a|s)=P(A=a_t|S=s_t) \rightarrow \pi_{\Theta}(y_t|x, y_{<t})$$

### Environment, state and Transition function

> When the policy outputs an action, <span style="color:red">**the state of the environment will be updated according to
a transition function**</span>, which is part of the environment.

> <span style="color:red">**Transition function**</span>: $P(s_{t+1}|a_t,s_t)$

### Reward

> After an action is taken, the environment provides a <span style="color:red">**reward
**</span> <span style="color:red">**$r_t$**</span> (positive, negative or zero), which characterizes the desirability of
> a given state or action.

Intuitively, we can <span style="color:red">**conceptualize RL as a trial and error process**</span>. As our agent acts
in its environment, the training process reinforces—either positively or negatively—observed behavior via the reward.
Hence, the name “reinforcement” learning.

#### Type of rewards

We distinguish two tipes of reward models

#####  <u>RLHf</u> (Reinforcment learning from Human Feedback)

- used for <span style="color: red;"><strong>subjective</strong></span> problems, it is not possible to objeectively determine the reward; the human feedback is necesary
- the objective function is based on the <span style="color: red;"><strong>Bradley-Terry formulation</strong></span>, based on the difference of rewards of pairs of output sequences.
- the objective function optimizes a <span style="color: red;"><strong>reward model</strong></span>

#####  <u>RLVR</u> (Reinforcment learning with Verifiable Reward)

- the reward can be assigned with deterministic functions (tests for code, or results for calculus, etc)
- The example is reasoning learning


### Process

![rl_training_diagram.png](img/rl_training_diagram.png)

Beginning from an initial state $s_0$ that is sampled from a distribution $d_0$ over the set of initial states,
the agent will repeatedly:

* Sample actions ($a_t$).

* Transition to a new state ($s_{t+1}$).

* Receive a reward ($r_t$).

This process will continue until the final state $s_t$ is reached in case:

* $s_t$ is a <span style="color:#FF0000">**terminal state**</span>
* a pre-defined <span style="color:#FF0000">**maximum number of steps**</span> has been reached

## Trajectory / Completion

The sequence of actions, states and rewards

![trajectory.png](img/trajectory.png)

In the LLM world the trajectory is called <span style="color: red;"><strong>completion</strong></span>:

> Given a prompt $x$, a language model generates a <span style="color: red;"><strong>completion</strong></span> $y=(y_1, y_2, \dots ,y_T)$ one token at a time 

## The optimization process

> Change model weights to <span style="color: red;"><strong>increase rewards</strong></span> to <span style="color: red;"><strong>maximize the expected rewards</strong></span> of the generated outputs of the model/policy


![alt text](img/preference_tuning.png)

* A prompt $x$ is given to the LLM
* A completion is returned and by the LLM 
* The completion is the input to a frozen Reward model
* the reward for the completion is part of the backward step to update the model weights (for both preference or objective)
* The target is to <span style="color: red;"><strong>maximize the expected reward of the trajectory/completion (from the policy),  given prompt</strong></span> (more generations with higher rewards)


> <span style="color: red;"><strong>Target function max</strong></span>
> $$max_{\Theta}J(\Theta)=\mathbb{E}_{\tau \thicksim \pi_{\Theta}}[R(\tau)]$$

## Policy gradient

When we want to optimize the weights we need the <span style="color: red;"><strong>gradient of the target function</strong></span> (<u>direction and magnitude of the steepest increase</u>)

n-dimensional 

$f:x \rightarrow \mathbb{R}^n$, then $\nabla_x f= 
\begin{pmatrix}
\frac{\delta f}{\delta x_1} \\
\frac{\delta f}{\delta x_2} \\
\vdots \\
\frac{\delta f}{\delta x_n} \\
\end{pmatrix}
$


We want to calculate


$\nabla_{\Theta} J(\Theta)$

### 1. Express the expected value as integral

With the trajectory sampled by the policy ($\tau \thicksim \pi_{\Theta}$) we express the expected value of the reward as the product of all possible (integral for continuos, sum for discrete)

* the <span style="color: red;"><strong>value of the function</strong></span> for that sample $\tau$: $R(\tau)$
* the <span style="color: red;"><strong>outcome</strong></span> (the result of the sampling process): $\pi_{\Theta}(\tau)$

$J(\Theta) = \int{R(\tau)\pi_{\Theta}(\tau)d\tau}$

We can assume regularity of the policy function (monotone continuos), so we transfer the gradient for the $\Theta$ dependent part

$\nabla J(\Theta) = \int R(\tau) \nabla\pi_{\Theta}(\tau)d\tau$

### 2. Use the log gradient properties

f we apply a <span style="color:red">**log derivative trick**</span>: 
* $\nabla log(f)=\frac{\nabla f}{f}$ we can write
* $\nabla (f)= f \cdot \nabla log(f)$
* so $\nabla_{\Theta}\pi_{\Theta}(\tau)=\pi_{\Theta}\nabla_{\Theta} \log{\pi_{\Theta}}$

So

$\nabla J(\Theta) = \int R(\tau)\nabla_{\Theta} \log{\pi_{\Theta}(\tau)} \pi_{\Theta}(\tau)d\tau = $

This is the <u>expected value</u> of (with the same outcome $\pi_{\Theta}(\tau)$)

> $=\mathbb{E}_{\tau \thicksim \pi_{\Theta}}[R(\tau)\nabla_{\Theta} \log{\pi_{\Theta}(\tau)}]$


### Intuition

* The gradient is by definition the direction in which the function increases fastest

* $\nabla_\Theta \pi$ is by definition the direction in which $\pi(\tau)$ increases fastest. Now $\frac{1}{\pi}$ is just a positive scalar (probabilities are $>0$), and multiplying a vector by a positive scalar changes its length but not its direction: 

* $$\nabla\log\pi = \tfrac{1}{\pi}\nabla\pi \quad\Longrightarrow\quad \text{same direction as } \nabla\pi$$

* $R(\tau) > 0$: step along the direction, so $\tau$ <span style="color: red;"><strong>  becomes more likely</strong></span>.


* $R(\tau) < 0$: the scalar flips the direction, so you step against it and $\tau$ <span style="color: red;"><strong> becomes less likely</strong></span>.

* Larger $|R|$ means a <span style="color: red;"><strong>bigger push</strong></span>.

> The gradient of the objective function is such that penalizes (reduces the probability) of trajectorys with negative rewards, increasing probability of trajectories of negative rewards.

## Vanilla response -  Monte Carlo algorithm

We want <span style="color: red;"><strong>a way to update the weights of our model</strong></span> based on the reward model output.

### A vanilla algorithm 

A typical algorithm of gradient ascend (no descend because we are maximizing the target function) would be:

* **STEP 1**: Sample a response of the model from its distribution

$$ y  \thicksim \pi_{\Theta}(\cdot|x) \: \text{with} \: x \thicksim \mathcal{D}$$

* **STEP 2**: calculate the reward given the input prompt and the response

$$R = R(x,y)$$

* **STEP 3**: compute the log probability gradient

$$ g=R \nabla log \pi_{\Theta}(y|x) $$

* **STEP 4**: update step (with + to maximize) of the model parameters

$$ \Theta_{NEW}= \Theta_{OLD} + \alpha g$$


* STEP 1 is <span style="color: red;"><strong>very expensive step</strong></span>: we need to wait for the complete sequence of tokens to be generated (cannot be parallelized) 

### Importance sampling ratio

A way to optimize the generation of the output is to <span style="color:red"><strong>use tokens generated by a pre-existent fixed model</strong></span> $\pi_{\Theta FIXED}$ <span style="color:red"><strong>with pre-generated completions</strong></span> $D=\{\tau_1,\tau_2,\ldots,\tau_N\}$

we can use these completions probabilities $\pi_{\Theta FIXED}(\tau_i)$ with

We said that we want to <u>maximize the reward when the trajectory is sampled from the training policy</u>

$max\mathbb{E}_{\tau \thicksim \pi_{\Theta}}[R(\tau)]= \int{R(\tau)\pi_{\Theta}(\tau)d\tau}$

We introduce now the fixed policy 

$\int{R(\tau)\frac{\pi_{\Theta}(\tau)}{\pi_{\Theta FIXED}(\tau)}\pi_{\Theta FIXED}(\tau)d\tau} = \mathbb{E}_{\tau \thicksim \pi_{\Theta FIXED}}[R(\tau)\frac{\pi_{\Theta}(\tau)}{\pi_{\Theta FIXED}(\tau)}]$

<span style="color:red"><strong>We moved to the expected value when $tau$ is sampled from the fixed policy</strong></span>

> **IMPORTANCE SAMPLING RATIO**: $\frac{\pi_{\Theta}(\tau)}{\pi_{\Theta FIXED}(\tau)}$

**With generation without the IMPORTANCE SAMPLING RATIO**


![alt text](img/llm_generation.png)

every new token is added to the input for the next time step, because we don't know the full ouptut upront

**With generation without the IMPORTANCE SAMPLING RATIO**

* We know the output sequence from the fixed policy
* we can pass the all sequence in <span style="color:red"><strong>parallel</strong></span> to the model
* the masked attention will make the policy to generate output probs properly
* in one single pass we can obtain what needs d-times generation loops
* we take the ouptut to calculate the importance sampling ration


### Algotithm problems

#### 1. Noisy gradients - reward baseline

If the values of the reward $R(y)$ have an high baseline (for instance, two completions, a good and a bad ones, have 101 and 100 as rewards) the gradient 
scales witht he value of the rewards (and the log of the policy), that <span style="color:red"><strong>makes 
the gradient to produce noisy updates</strong></span> with big updates for goods and bad rewards. (high variance)

We can create a baseline (for instance at 100) and <span style="color:red"><strong>assign rewards values as 
differences compared to the baseline</strong></span>.

![alt text](img/low_variance_gradients.png)

#### 2. Reward on completion not on tokens

The reward is applied at completion level. 

![alt text](img/token_reward.png)

The anwer is correct so it will get <u>a positive reward incentivising all the tokens of the completions to appear, but the first part of the output is not correct</u>

<span style="color:red"><strong>We need a token level token reward</strong></span>

#### 2. Reward hacking - contstraints on the reward update

The model of the policy it is already quite good, we don't want to have regressions just to "<u>try to satisfy the reward function</u>" (sometimes <u>the reward is not aligned with the end goal</u>).


## Optimization Algoritm: PPO - Proximal Policy Optimization

* <span style="color:red"><strong>Proximal</strong></span> -> not too far to the original policy
* Maximize <span style="color:red"><strong>advantages (training value function)</strong></span>
* Limit <span style="color:red"><strong>big deviation from the original policy</strong></span> (Clipping or KL penalty)

### Value function and advantage

> We know that rewards applies to completions, the <span style="color:red"><strong>value function</strong></span> tries to estimate, for each generated token in the completion at time $t$, what <u>would be the expected final reward</u>, given the generated output sequence up until $t$.

$$V^\pi(x,y_{<t})=\mathbb{E}[R_{FUTURE}|x,y_{<t}]$$

This is a <span style="color:red"><strong>token level</strong></span> estimation

![alt text](img/value_function.png)

* In the completion $y$, the token `[In]` has a $0.6$ expeted final reward
* then it becomes $0.7$ for `[In][the]`
* the token `[box]` is a relevant information in the output, so the value function for `[In][the][box]`  increases to $0.95$ 
* the last token has the same value as the reward for the whole sequence

> The <span style="color:red"><strong>(approximated) advantage</strong></span> is the token (action) contribution to the exepcted reward . 
> It is the difference of the value function before and after the token (action). <span style="color:red"><strong>Token level function</strong></span>

$$A(x,y_{<t},y_t)=V^\pi(x,y_{\leq t})-V^\pi(x,y_{<t})$$

* it is <u>approximated</u> because the fact that the current token is given can influence the possible futre token value functions. The real formulation includes a sort of backward contribution from future tokens into the current ones. In real implementaions, an operator called <span style="color:red"><strong>GAE (Generalized Advantage Estimator)</strong></span> is used $GAE(r,v) \rightarrow A$
* it is also <u>baseline based</u>, because it is given by the difference with previous values.

> the <u>value model</u> (MLP) is trained at the same time with the policy so that training policy weight update influences the value model training and vice versa

### Optimization ratio advantage based

The optimizaion points to maximizing the expected value of the advantage (before that was based on the reward)

$$\mathbb{E_t}[R_t] \rightarrow \mathbb{E_t}[A_t]$$

The expected value is calculated on the same policy $\pi$ <u>resuing multiple time batches of generated completions</u>, to mitigate the performance issue with generation. We use the <span style="color:red"><strong>IMPORTANCE SAMPLING RATIO</strong></span> when the fixed model is the same policy under training when the intial batch is generated $\pi_{FIXED}=\pi_{OLD}$ (we know all the values of $\pi_{OLD}(y_i)$ for each $y_i \in B_{atch}$. 

The expected value to maximize is

$$\mathbb{E_t}\left[\frac{\pi_{\Theta}(y|x,y_{<t})}{\pi_{OLD}(y|x,y_{<t})}A_t\right] \: aka \: \mathbb{E_t}\left[\rho_t(\Theta) A_t\right]$$

### Prevent large gradient updates 1 - clipping

As we have seen in the problem 1. we can have large gradient updates

The target function $J=\mathbb{E_t}\left[\rho A\right]$ has a linear dependency with the ration $\rho$. This means that the maximization process, 
when $A>0$ will tend to produce higher values of the ratio to accelerate the 
optimization, but this will create higher gradient values. 

So the idea is to clip values of $\rho$ ($A$ depends on the fixed reward model even though it is still trained), in order to limit the magnitude of the gradient update.

![alt text](img/rho_clipping_a_positive.png)

After 1 (when the ratio tells that the old and the new policy are the same)
we leave room for an additional increase of $\epsilon$ and than we clip $\rho$

The same happens when $A<0$ we don't want the gradient step to be too large

![alt text](img/rho_clipping_a_negative.png)

### Prevent large gradient updates 2 - 

#### The KL divergence operator 

The KL divergence operator quntifies the "distance" between two probability 
distributions $P$ and $Q$.

![alt text](img/kl_divergence.png)

#### KL penalty (Penalize difference in policy distributions)

In the case of PPO, the two distributions are $\pi_{\Theta}$ ($P$) and $\pi_{REF}$ ($Q$)

<u>Note</u>: in this case $\pi_{REF}$ is a sepatated fixed policy, not like 
$\pi_{OLD}$ of clipping, that is the same model outputting a reused batch of input sequences.


The formulation of the target function becomes 


$$J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[R(\tau)-\beta D_\mathrm{KL}\left(\pi_\theta\|\pi_{\text{ref}}\right)\right]=\mathbb{E}_{\tau\sim\pi_\theta}\left[R(\tau)-\beta\log\frac{\pi_\theta(\tau)}{\pi_{\text{ref}}(\tau)}\right]$$

so we have a <span style="color:red"><strong>modified reward </strong></span>

$$
\boxed{
R_{\text{KL}}(\tau)=
R(\tau)-\beta\log
\frac{\pi_\theta(\tau)}
  {\pi_{\text{ref}}(\tau)}
}
$$

We can interpret this as follows:
- If the current policy assigns a trajectory a higher probability than the reference policy, it receives a penalty.
- If the current policy assigns it a lower probability, the KL contribution is negative, so subtracting it increases the modified reward.
- If both policies assign the same probability, there is no penalty.

> The model is therefore encouraged to improve its reward while staying relatively close to its original behavior.

#### The coefficent $\beta$

The coefficient $\beta$ controls the trade-off between reward maximization and preserving the reference policy. 
- Small $\beta$:the model prioritizes reward and can move further from the reference policy.
- Large $\beta$:the model prioritizes staying close to the reference policy.

#### Disadvantage with PPO - value function

> PPO requires training a value funcion next to the policy which is a lot of a hassle

## GRPO - Group Related Policy Optimization

* <span style="color:red"><strong>maximize advantage without a training value function</strong></span> (as done by PPO)
*  Limit <span style="color:red"><strong>big deviation from the original policy</strong></span>

### Advantage witout a value function

>The advantage is calculated over a number of outputs from the training policy 
given the prompt. 

It is a king of avarage of the rewards

* Given prompt $x$ $G$ outputs are generated $o_1, o_2, \dots,o_G$ <span style="color:red"><strong>group</strong></span>
* For each observation $(x, o_i)$ the advantage is 

$$\hat{A_i}=\frac{R(x,o_i)-mean(R(x,o_0),R(x,o_1),\dots,R(x,o_G))}{std(R(x,o_0),R(x,o_1),\dots,R(x,o_G))}$$

It is a standardized avarage of the current observation, giving a measurement on how the observation performs respect to the group

The target function contains both clipping and KL penalty

![alt text](img/grpo_target_function.png)

### Differences between GRPO and PPO

* Yellow boxes are training models
* Blue boxes are fixed
* The backward arrows indicate the backpropagation step for the update step

![alt text](img/grpo_diagram.png)


![alt text](img/ppo_diagram.png)

* GRPO does not need a training value model (less overhead) 
* GRPO uses a completion level advantage estimation
* PPO uses a token based value function to calculate advantage

* Both GRPO and PPO use IMPORTANCE SAMPLING ratio from $\pi_{OLD}$
* Both apply clippling to decrease the gradient magnitude
* both use KL penalty from a reference policy  $\pi_{REF}$


### Drawback on completion based advantage

One of the major issues with <span style="color:red"><strong>GRPO is that it does not have a toekn level advantage function formulation</strong></span>

Consider the example with the reasoning (CoT) steps

x = `Teddy is in a sealed box. The box moves to
the kitchen. Where is Teddy?`


| Output          | Step 1                                                     | Step 2                                                        | Answer                                                                   |
| :-------------- | :--------------------------------------------------------- | :------------------------------------------------------------ | :----------------------------------------------------------------------- |
| *O*<sub>1</sub> | <span style="color:green">Teddy stays in the box</span>    | <span style="color:green">The box moves to the kitchen</span> | <span style="background-color:#d9ead3;padding:2px 0.35em">Kitchen</span> |
| *O*<sub>2</sub> | <span style="color:red">Teddy climbs out of the box</span> | <span style="color:red">Teddy walks to the kitchen</span>     | <span style="background-color:#d9ead3;padding:2px 0.35em">Kitchen</span> |
| *O*<sub>3</sub> | <span style="color:green">Teddy stays in the box</span>    | <span style="color:red">The box stays in the room</span>      | <span style="background-color:#f4cccc;padding:2px 0.35em">Room</span>    |
| *O*<sub>4</sub> | <span style="color:red">Teddy climbs out of the box</span> | <span style="color:red">Teddy stays in the room</span>        | <span style="background-color:#f4cccc;padding:2px 0.35em">Room</span>    |

The <span style="color:red"><strong>reward promotes the final answer regardless of intermediate faulty steps in the output</strong></span>.

* this makes the training <span style="color:red"><strong>noisy</strong></span>
* furthermore GRPO learns on everage of groups of output that makes the learning <span style="color:red"><strong>slow</strong></span>


### Desiderata

* On-policy training (we don't rely on an external fixed model to train the policy). We could achieve that by training the model on 
its own output
* Token level credit assignement (advantage) 
In the function  ![alt text](img/grpo_target_function.png)

The advantage is $A_i$ because it depends on the completion $o_i$; 
we would prefer having a $A_{i,t}$ per token
We have <span style="color: red;"><strong>distillation</strong></span> for that (transfer information from one model to the other)
* Avoid additional model training (Value function on PPO)

## The reversed KL divergence

Soppose we have two models:

- **Teacher** $p_T(y|x)$: a large, powerful model that produces a probability distribution over possible responses.
- **Student** $p_S(y|x)$: a smaller model that we want to train to imitate the teacher.

We define the <span style="color: red;"><strong>forward KL divergence</strong></span> as

$D_{KL}(p_T\|p_S)=\sum_y p_T(y)\log\frac{p_T(y)}{p_S(y)}$

> samples are weighted according to the <u>teacher</u> distribution. 

> The student get penalized when does not generate samples that are likely to be generated by the teacher (low $p_s$, high $p_t$ -> high divergence)


and the <span style="color: red;"><strong>reversed KL divergence</strong></span>

$D_{KL}(p_S\|p_T)=\sum_y p_S(y)\log\frac{p_S(y)}{p_T(y)}$

> samples are weighted according to the <u>student</u> distribution.

> The student **does not** get penalized when does not generate samples that are likely to be generated by the teacher (low $p_s$, high $p_t$ -> low divergence). But it **still receives low penalties for other tokens "accpeted" by the teacher**. 


### Mode-covering vs Mode-seeking

So we can summerize 

* <span style="color: red;"><strong>Mode covering</strong></span>: the student is forced to cover all high probabilities peaks of the teacher. The teacher forces the student distribution

* <span style="color: red;"><strong>Mode seeking</strong></span>: the student can seek its own probability distribution as long as it is in line with the teacher's one. 

![alt text](img/mode_seeking_covering.png)

## On policy distillation

* The training policy (**student**) generates an output from the prompt
* Each new generated token, is given to the **teacher** model to verify if it "makes sense" to it.

For instance, in the generated tokens in the previous example, `climbs` and `stays` are penalized by the teacher


### Target function
The target function becomes

$\boxed{\mathcal{L}_{reverse}=\mathbb{E}_{y\sim p_S}\left[\log\frac{p_S(y|x)}{p_T(y|x)}\right]=\sum_y p_S(y|x)\log\frac{p_S(y|x)}{p_T(y|x)}}
$

> This is <span style="color:red"><strong>on-policy</strong></span> because the student is learning by its own behavior

>This is the fundamental reason Reverse KL is associated with on-policy distillation.

### Example

Suppose the teacher knows two ways to solve a mathematical problem:
1. A long explanation using algebra.
2. A short explanation using a clever identity.
  
The student currently knows only the algebraic approach.

**Off-policy distillation**:

The teacher generates examples using both approaches. The student must learn to reproduce the teacher's overall distribution, including both strategies.

**On-policy distillation**:

The student generates its own algebraic solution. The teacher evaluates the student-generated tokens and provides feedback about how probable they are under the teacher's distribution.

The student learns to improve its own behavior, rather than necessarily learning every behavior the teacher can exhibit.

This is particularly useful when the teacher and student have different capabilities or when the teacher's full response distribution is too broad for the student to reproduce.

### Token level distillation

we can extend the distillation at level of the token

$\boxed{\mathcal{L}_{reverse}=\sum_y\sum_{t=1}^T p_S(\cdot |x,y_{<t})\log\frac{p_S(\cdot|x,y_{<t})}{p_T(\cdot|x,y_{<t})}}
$

This has two important characteristics:
1. The <span style="color:red"><strong>student generates the sequence</strong></span>, determining the contexts $y_{<t}$ on which it is trained.
2. At every context, <span style="color:red"><strong>the teacher provides a probability distribution over the next possible tokens</strong></span>.

On-policy distillation exposes the student to the contexts it actually creates.

### The gradient of the target function

$\boxed{\mathcal{L}(\theta)=\sum_y p_S(y|x;\theta)\log\frac{p_S(y|x;\theta)}{p_T(y|x)}}$

The gradient with the product rule <span style="color:red"><strong>∇ ( f ⋅ g ) = ∇ f ⋅ g + f ⋅ ∇ g</strong></span>


$
\begin{aligned}
\nabla_\theta\mathcal{L}
=&
\sum_y \nabla_\theta p_S(y)
\log\frac{p_S(y)}{p_T(y)}
\\
&+
\sum_y p_S(y)
\nabla_\theta\log\frac{p_S(y)}{p_T(y)}
\end{aligned}
$

in the first term we can use the <span style="color:red"><strong>log rule ∇f=f ∇ log(f)  $(\alpha)$</strong></span> we have

$\nabla_\theta p_S(y)=p_S(y)\nabla_\theta\log p_S(y)$

the second term has the teacher fixed, its distribution does not depend on $\theta$, so:

$\nabla_\theta\log\frac{p_S(y)}{p_T(y)}=\nabla_\theta\log p_S(y)$

so we have 

$
\begin{aligned}
\nabla_\theta\mathcal{L}
=&
\sum_y p_S(y)\nabla_\theta\log p_S(y)\log\frac{p_S(y)}{p_T(y)}
\\
&+
\sum_y p_S(y)
\nabla_\theta\log p_S(y)
\end{aligned}
$

on the <u>second term</u> we apply <span style="color:red"><strong>$(\alpha)$</strong></span> 

$\sum_y p_S(y)\frac{\nabla_\theta p_S(y)}{p_S(y)}=\sum_y \nabla_\theta p_S(y)=\nabla_\theta \sum_y p_S(y)$

but $\sum_y p_S(y)=1$ so $\nabla_\theta \sum_y p_S(y)=0$

This removes the entire second term.

the <span style="color:red"><strong>gradient</strong></span> is then 


$\boxed{\nabla_\theta \mathcal{L}(\theta)=\sum_y p_S(y)\nabla_\theta\log p_S(y)\log\frac{p_S(y)}{p_T(y)}}$

or in expected value notation

$\boxed{\nabla_\theta \mathcal{L}(\theta)=\mathbb{E}_{y\sim p_S}\left[ \nabla_\theta\log p_S(y)\log\frac{p_S(y)}{p_T(y)} \right]}$

### The distillation reward $R_{distil}(y)$

In the policy gradient we have seen that the target function is

<span style="color:red"><strong>policy gradient function</strong></span>

$\nabla_\theta J(\theta)=\mathbb{E}_{y\sim p_S}\left[R(y)\nabla_\theta\log p_S(y)\right]$

if we compare it with the on-policy distillation target function gradient we can extract a reward function 

$\boxed{ R_{distil}(y)= \log\frac{p_S(y)}{p_T(y)}}$

Considering the <u>weight update rule</u> for the SGD 

$\theta_{\text{new}}=\theta_{\text{old}}-\alpha\nabla_\theta\mathcal{L}$

we have the following cases

| Distillation reward                            | Weight update contribution             | Effect                                         | Intuition     |
| :--------------------------------------------- | :------------------------------------- | ---------------------------------------------- | --- |
| Positive  $p_S(y)>p_T(y)$ so $R_{distil}(y)>0$ | $-\alpha R(y)\nabla_\theta\log p_S(y)$ | Decrease the probability of the sampled output |The student generates an output more frequently than the teacher would. The optimization pushes the student away from that output     |
| Negative  $p_S(y),p_T(y)$, so $R_{distil}(y)<0$ | $+\alpha \cdot abs(R(y))\nabla_\theta\log p_S(y)$                                        |   Increase the probability of the sampled output                                              | The student generates an output less frequently than the teacher would. The optimization pushes the student towards that output.    |




