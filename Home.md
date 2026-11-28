```
PART 1 - EXAM PATTERN GUIDE
Model paper: 100 marks, 4 questions x 25 marks, one per module:
  Q1  Module 1  GenAI, LLMs, Transformers, Prompt engineering, API vs self-host
  Q2  Module 2  PEFT (LoRA/QLoRA), hyperparameters, RLHF (SFT->RM->PPO)
  Q3  Module 3  Embeddings, semantic retrieval, HNSW, RAG pipeline, chunking
  Q4  Module 4  Agents, planner/executor/memory/feedback, ReAct, guardrails
  Responsible AI (S6) is in the syllabus but not in the model paper -> expect it
  as a sub-part or inside an integrated scenario (bias, fairness metrics,
  mitigation, governance).

Pattern of each question: a(i)/a(ii) = 2-4 mark theory; b = 6 mark explain/
compare; c = 6-7 mark scenario; d = 5-6 mark scenario/compare.
Verbs: "Explain" (theory + example), "Compare" (TABLE mandatory),
"Demonstrate with examples" (write actual prompts), "Suggest with values"
(give numbers: old -> new), "Identify ... and suggest" (name + fix),
"Write the sequence" (trace format Thought/Action/Observation).

Time plan (3 hrs): ~40 min per question, 10 min revision. Draw at least one
diagram per question. Always put a table in any "differ/compare" question.

################################################################################
PART 2 - INDEX: QUESTION WORDING -> ANSWER NUMBER
################################################################################
MODULE 1 (Part 3)
 A1.1  What is GenAI / define generative AI / creative AI
 A1.2  Discriminative vs generative models (P(Y|X) vs P(X), P(X,Y))     [T1]
 A1.3  Traditional AI vs Generative AI                                  [T2]
 A1.4  History / timeline of GenAI (GAN->Transformer->GPT->ChatGPT)
 A1.5  AI > ML > DL > GenAI hierarchy; foundation models, LLM/LMM/reasoning
 A1.6  GenAI model families (GAN, VAE, autoregressive, diffusion, flow)  [T3]
 A1.7  What is an LLM; "large/language/model"; self-supervised; emergent
 A1.8  Transformer architecture & self-attention (GPT-4/LLaMA)     [D1]
 A1.9  Decoder-only GPT next-token generation; tokens & cost         [D2]
 A1.10 Encoder vs decoder vs encoder-decoder (BERT/GPT/T5)              [T4]
 A1.11 Popular LLMs: GPT, FLAN-T5, LLaMA-2, Falcon, Mistral/Mixtral      [T5]
 A1.12 Models per modality: text-to-text, image-to-vector, audio-to-text
 A1.13 LLM limitations (hallucination, bias, cost, copyright ...)
 A1.14 Prompt engineering: definition, structure (system/user/assistant)
 A1.15 Generation parameters: temperature, top-p, max length, penalty
 A1.16 Prompt guidelines & iterative prompt lifecycle                [D3]
 A1.17 Zero / one / few-shot prompting                                  [T6]
 A1.18 Chain-of-Thought vs prompt chaining; role/structured prompting   [T7]
 A1.19 API-based vs self-hosted LLMs; open vs closed ecosystem          [T8]
 A1.20 LLM evaluation: benchmarks ARC/HellaSwag/MMLU/TruthfulQA
 A1.21 BLEU, ROUGE, BERTScore, LLM-as-judge, SummEval dimensions
 A1.22 GenAI application stack (foundation/data/tooling); LangChain pipeline
 A1.23 Use cases (retail, healthcare, tech, creative)
 A1.S1-S6 Scenario variations (vague chatbot prompts, deployment choice ...)

MODULE 2 (Part 4)
 A2.1  Why fine-tune; pre-training vs fine-tuning vs prompting
 A2.2  Full fine-tuning memory cost (12 bytes/param, 65B=780GB)
 A2.3  PEFT definition; PEFT vs full fine-tuning                        [T9]
 A2.4  PEFT families: subset, adapters, prompt tuning, prefix tuning   [T10]
 A2.5  LoRA principle, rank, W0+BA, why small matrices               [D4]
 A2.6  Where to apply LoRA (Wq, Wv), results, r choice
 A2.7  QLoRA: NF4, paged optimizer, (double quantization)            [D5]
 A2.8  LoRA vs QLoRA; when to choose which                             [T11]
 A2.9  PEFT hyperparameters (lr, rank, alpha, dropout, batch)
 A2.10 Training metrics (loss curves, overfitting, perplexity, BLEU)
 A2.11 Alignment, HHH, misalignment consequences
 A2.12 RLHF pipeline SFT -> RM -> PPO                                [D6][T12]
 A2.13 Supervised fine-tuning (SFT) details & limits
 A2.14 Reward model: architecture, data, pairwise loss
 A2.15 PPO: objective, KL penalty, actor/critic/reference/RM, GAE, clip
 A2.16 PPO/RLHF hyperparameters (lr, rollout, beta ...)
 A2.17 Human preferences role; ChatGPT, Claude (Constitutional AI)
 A2.18 RLHF challenges: reward hacking, instability, annotation fatigue
 A2.19 DPO                                                           [D7]
 A2.20 GPO/GRPO; PPO vs DPO vs GPO/GRPO                                 [T13]
 A2.21 RAG vs fine-tuning (when which)                                  [T14]
 A2.S1-S6 Scenarios (16 GB GPU, reward hacking, overfitting DPO ...)

MODULE 3 (Part 5)
 A3.1  RAG definition; why LLMs need retrieval; R/A/G roles
 A3.2  RAG workflow / architecture                                    [D8]
 A3.3  Information retrieval components; BM25/TF-IDF
 A3.4  Embeddings: what and how                                       
 A3.5  Semantic (dense) vs keyword retrieval                            [T15]
 A3.6  Dense retrieval limitations
 A3.7  Chunking: role, strategies; one vs multiple vectors     [D9][T16]
 A3.8  Similarity metrics (cosine, Euclidean, dot, Manhattan)
 A3.9  k-NN exact vs ANN search                                         [T17]
 A3.10 HNSW in detail; HNSW vs exhaustive                            [D10]
 A3.11 IVF, PQ, LSH; index comparison                                   [T18]
 A3.12 Vector database: definition, CRUD, examples
 A3.13 Re-ranking (cross-encoder), two-stage retrieval
 A3.14 RAG evaluation: MAP, citation precision/recall, faithfulness, RAGAS
 A3.15 Advanced RAG: query rewriting, multi-query, multi-hop, routing, agentic
 A3.16 Multimodal RAG                                           [D11][T19]
 A3.17 CLIP and ViT                                             [D12][T20]
 A3.S1-S6 Scenarios (medical aspirin, HR policy bot, fashion search ...)

MODULE 4 (Part 6)
 A4.1  AI agent definition; GenAI agent properties
 A4.2  Agent vs LLM                                                      [T21]
 A4.3  Agentic AI vs AI agent; progression LLM->RAG->agent->agentic
 A4.4  Agent architecture & five-step loop                           [D13]
 A4.5  Planner, Executor, Memory, Feedback                           [D14]
 A4.6  Agent types: reactive vs deliberative; tool-using vs planning [T22][T23]
 A4.7  Tools, toolkits, chains, callbacks                                [T24]
 A4.8  Zero-shot agent, ReAct, Plan-and-Execute                  [D15][T25]
 A4.9  Planner-Executor-Critic                                       [D16]
 A4.10 Memory types (short/long term), reflection, action selection
 A4.11 Frameworks: LangChain, LangGraph, AutoGen, CrewAI                 [T26]
 A4.12 Guardrails and agent limitations; risks of autonomy
 A4.S1-S6 Scenarios (GNN papers, Japan ReAct, irrelevant result, CS agent)

RESPONSIBLE AI (Part 7)
 A5.1  Responsible AI definition & 5 principles; socio-technical view
 A5.2  Case studies (Gender Shades, COMPAS, Amazon, healthcare proxy)
 A5.3  Types and sources of bias
 A5.4  Fairness metrics (DP, EO, EOdds, predictive parity, calibration)
 A5.5  Impossibility theorem; choosing a metric
 A5.6  Bias detection (disaggregation, disparate impact 0.8, counterfactual)
 A5.7  Mitigation: pre/in/post-processing                                [T27]
 A5.8  AIF360 and Fairlearn
 A5.9  Bias audit lifecycle                                          [D17]
 A5.10 GenAI-specific risks (hallucination, deepfakes, RLHF bias)
 A5.11 Law, design, engineering (EU AI Act, GDPR, DP, FL, LIME/SHAP)
 A5.12 Open challenges & future trends
 A5.S1-S4 Scenarios (hiring LLM, loan model, deepfake, medical bot)

PART 8  Model paper fully solved: M-Q1 ... M-Q4 (with corrections)
PART 9  Integrated 25-mark questions I-1 ... I-8
PART 10 Revision: concept map, definitions, formulas, diagrams list, keywords,
        common mistakes

TABLE LIST  T1..T27   DIAGRAM LIST  D1..D17 (location shown in brackets above)

################################################################################
PART 3 - MODULE 1: GENERATIVE AI, LLMs, TRANSFORMERS, PROMPT ENGINEERING
################################################################################

--------------------------------------------------------------------------------
A1.1 [MEDIUM] What is Generative AI? (2-3 marks)
--------------------------------------------------------------------------------
Definition: Generative AI ("creative AI", S1) is a subset of machine learning
whose models learn the distribution of training data and GENERATE NOVEL
content - text, images, audio, video, code - that resembles that data.
Key points:
 - Learns patterns/structure, not just decision boundaries.
 - Trained with large unlabeled data (self-supervised), then adapted.
 - Pipeline (S1): Data -> Pre-training (foundation model) -> Fine-tuning/
   adaptation -> Tasks (QA, sentiment, information extraction, captioning,
   object recognition).
Example: ChatGPT writes an email; DALL-E draws "a dog in a tuxedo".
Conclusion: GenAI shifts AI from "recognise/predict" to "create".

--------------------------------------------------------------------------------
A1.2 [HIGH] Discriminative vs Generative models (3 marks)            TABLE T1
--------------------------------------------------------------------------------
Discriminative: learns the boundary between classes, the conditional
P(Y|X). Generative: learns how data itself is produced, P(X) or joint
P(X,Y) (or P(X|Y)), so it can SAMPLE new X.
S1 illustration: discriminative -> "is this a dog?"; generative -> "draw a dog
in a tuxedo".

T1  DISCRIMINATIVE vs GENERATIVE
+------------------+-----------------------------+-------------------------------+
| Aspect           | Discriminative              | Generative                    |
+------------------+-----------------------------+-------------------------------+
| Learns           | P(Y|X), decision boundary   | P(X) / P(X,Y), data distrib.  |
| Output           | Label / score               | New data samples              |
| Typical task     | Classification, regression  | Text/image/audio generation   |
| Examples         | Logistic regr., SVM, BERT   | GPT, LLaMA, GAN, VAE,         |
|                  | classifier, spam filter     | Diffusion (Stable Diffusion)  |
| Data need        | Labeled                     | Mostly unlabeled (self-sup.)  |
| Compute          | Lower                       | Much higher                   |
+------------------+-----------------------------+-------------------------------+
Why generative suits text generation: an LLM models
P(x_t | x_1..x_{t-1}); multiplying these gives P(whole sequence), so it can
sample one token at a time and produce fluent, context-aware new text.
Conclusion: discriminative = "judge", generative = "creator".

--------------------------------------------------------------------------------
A1.3 [MEDIUM] Traditional AI vs Generative AI                         TABLE T2
--------------------------------------------------------------------------------
T2
+----------------+----------------------------+--------------------------------+
| Aspect         | Traditional AI/ML          | Generative AI                  |
+----------------+----------------------------+--------------------------------+
| Goal           | Predict/classify/decide    | Create new content             |
| Models         | Rules, trees, SVM, CNN cls | Transformers, GAN, diffusion   |
| Data           | Task-specific labeled      | Massive unlabeled, then tuned  |
| Scope          | One model per task         | One foundation model, many tasks|
| Interface      | Features in, label out     | Natural-language prompt        |
| Risks          | Bias, errors               | + hallucination, deepfakes,    |
|                |                            |   copyright, misuse            |
+----------------+----------------------------+--------------------------------+

--------------------------------------------------------------------------------
A1.4 [MEDIUM] History / timeline of GenAI (S1)
--------------------------------------------------------------------------------
2014 GANs (Goodfellow) | 2017 Transformer ("Attention is All You Need") |
2018 BERT, GPT-1 | 2019 StyleGAN, GPT-2 | 2020 GPT-3 (175B) |
2021 ViT, CLIP, DALL-E | 2022 ChatGPT (GPT-3.5 + RLHF), DALL-E 2, Stable
Diffusion | 2023 GPT-4, LLaMA/LLaMA-2, Claude, Mistral.
Note: S1 places Stable Diffusion in 2023; its public release was Aug 2022
(LIT). Either is acceptable if you state "2022-23".

--------------------------------------------------------------------------------
A1.5 [MEDIUM] AI > ML > DL > GenAI; Foundation models (S1)
--------------------------------------------------------------------------------
  +--------------------------------------------------+
  | AI: machines doing intelligent tasks             |
  |  +--------------------------------------------+  |
  |  | ML: learn from data                        |  |
  |  |  +--------------------------------------+  |  |
  |  |  | DL: deep neural networks             |  |  |
  |  |  |  +--------------------------------+  |  |  |
  |  |  |  | GenAI / LLMs                   |  |  |  |
  |  |  |  +--------------------------------+  |  |  |
  |  |  +--------------------------------------+  |  |
  |  +--------------------------------------------+  |
  +--------------------------------------------------+
Foundation model: large model pre-trained on broad data, adaptable to many
tasks. Branches (S1): LLMs (text), LMMs (large multimodal: text+image+audio,
e.g. GPT-4o, Gemini), Reasoning models (o1/o3 style - think step by step).

--------------------------------------------------------------------------------
A1.6 [ADDITIONAL] GenAI model families                                TABLE T3
--------------------------------------------------------------------------------
T3
+---------------+-------------------------------+-----------------+-------------+
| Family        | Idea                          | Example         | Weakness    |
+---------------+-------------------------------+-----------------+-------------+
| GAN           | Generator vs discriminator    | StyleGAN        | Unstable,   |
|               | adversarial game              |                 | mode collapse|
| VAE           | Encode to latent distribution,| VAE image gen   | Blurry      |
|               | decode samples                |                 |             |
| Autoregressive| Predict next token            | GPT, LLaMA      | Slow seq.   |
| Transformer   |                               |                 | decoding    |
| Diffusion     | Learn to denoise from noise   | Stable Diffusion| Many steps  |
|               |                               | DALL-E 2        |             |
| Flow-based    | Invertible transforms, exact  | Glow            | Heavy arch. |
|               | likelihood                    |                 |             |
+---------------+-------------------------------+-----------------+-------------+

--------------------------------------------------------------------------------
A1.7 [HIGH] What is a Large Language Model? (3-4 marks)
--------------------------------------------------------------------------------
Definition: An LLM is a very large Transformer-based neural network trained on
huge text corpora with SELF-SUPERVISED learning (the target - the next token -
comes from the input itself) to predict the next token; it can then be
adapted by fine-tuning/prompting (transfer learning).
 - LARGE: trained on massive data (trillions of tokens) with billions of
   parameters.  LANGUAGE: works on text/tokens.  MODEL: predicts next token.
 - "GPT is the LLM; ChatGPT is the application" (S1).
 - Emergent abilities: zero-shot/few-shot task solving, reasoning, appear with
   scale without explicit training.
Example: "The capital of France is" -> "Paris" (highest-probability token).
Limit: it predicts plausible text, not verified truth -> hallucination.

--------------------------------------------------------------------------------
A1.8 [HIGH] Transformer architecture and self-attention (4-6 marks)    DIAGRAM D1
--------------------------------------------------------------------------------
Definition: The Transformer (Vaswani et al., 2017) is a neural architecture
that replaces recurrence with ATTENTION, processing all tokens in parallel.
Components (S1):
 1. Input embeddings - token -> dense vector.
 2. Positional encoding - injects word order (attention itself is order-blind).
 3. Multi-head self-attention - each token attends to every other token.
 4. Feed-forward network - per-token non-linear transform.
 5. Residual connections + Layer Normalization - stable deep training.
 6. Output linear + softmax - distribution over vocabulary.

D1  TRANSFORMER (encoder-decoder, original)
        Inputs                               Outputs (shifted right)
          |                                         |
   [Input Embedding]                        [Output Embedding]
          + Positional Enc.                         + Positional Enc.
          |                                         |
  +-------v---------+  xN               +-----------v-----------+ xN
  | Multi-Head      |                   | Masked Multi-Head     |
  | Self-Attention  |                   | Self-Attention        |
  | Add & Norm      |                   | Add & Norm            |
  | Feed Forward    |------- K,V ------>| Cross-Attention (Q    |
  | Add & Norm      |                   |  from decoder)        |
  +-----------------+                   | Add & Norm            |
       ENCODER                          | Feed Forward, Add&Norm|
                                        +-----------+-----------+
                                                    |
                                          [Linear] -> [Softmax]
                                                    |
                                          Next-token probabilities

Self-attention working:
  Each token vector x is projected to Query Q = xWq, Key K = xWk,
  Value V = xWv.
     Attention(Q,K,V) = softmax( Q K^T / sqrt(d_k) ) V
  Score = how much token i should "look at" token j; softmax -> weights;
  output = weighted mix of values. Multi-head = several attention
  computations in parallel, each learning different relations (syntax,
  coreference, semantics); outputs concatenated.
Example: "The robot picked up the ball because IT was light" - attention links
"it" to "ball".
Why critical for GPT-4/LLaMA:
 - Captures long-range dependencies (no vanishing memory as in RNN/LSTM).
 - Parallel computation -> trains on trillions of tokens on GPUs; scales to
   billions of parameters.
 - Context-dependent meaning (same word, different sense).
 - Causal (masked) self-attention makes autoregressive generation possible.
Pros: parallelism, long context, transfer learning. Cons: attention cost
O(n^2) in sequence length; large memory; limited context window.
Conclusion: Transformer = backbone of all modern LLMs; self-attention is the
mechanism that gives them context understanding at scale.

--------------------------------------------------------------------------------
A1.9 [HIGH] Decoder-only GPT: how text is generated                 DIAGRAM D2
--------------------------------------------------------------------------------
Steps (S1): text -> tokens -> embeddings (+position) -> stacked masked
self-attention blocks -> probability over vocabulary -> pick/sample next token
-> append -> repeat (autoregressive) until end token / max length.

D2  DECODER-ONLY GPT
  "I love deep" -> [Tokenizer] -> [I][love][deep]
                         |
                 [Token Emb + Pos Emb]
                         |
           +-------------v--------------+
           | Masked Multi-Head Attention|  (token sees only the past)
           | Add & Norm                 |
           | Feed Forward + Add & Norm  |   x N layers
           +-------------+--------------+
                         |
                  [Linear + Softmax]
                         |
        P(next) : learning 0.62, sea 0.08, ...
                         |
             choose "learning" -> append -> loop
Tokens and cost: APIs charge per token (input + output); context window is
measured in tokens (~0.75 words/token in English).
Training: self-supervised next-token prediction (cross-entropy loss).

--------------------------------------------------------------------------------
A1.10 [MEDIUM] Encoder-only vs Decoder-only vs Encoder-Decoder        TABLE T4
--------------------------------------------------------------------------------
T4
+-----------------+-------------------+--------------------+--------------------+
| Aspect          | Encoder-only      | Decoder-only       | Encoder-Decoder    |
+-----------------+-------------------+--------------------+--------------------+
| Attention       | Bidirectional     | Causal (masked)    | Bi enc + causal dec|
|                 |                   |                    | + cross-attention  |
| Pre-training    | Masked LM (MLM)   | Next-token (CLM)   | Span corruption /  |
|                 |                   |                    | fill-in-the-blank  |
| Best for        | Understanding:    | Generation, chat,  | Seq2seq: translate,|
|                 | classify, NER,    | code, reasoning    | summarise, QA      |
|                 | embeddings        |                    |                    |
| Examples        | BERT, RoBERTa     | GPT, LLaMA, Falcon,| T5, FLAN-T5, BART  |
|                 |                   | Mistral            |                    |
+-----------------+-------------------+--------------------+--------------------+

--------------------------------------------------------------------------------
A1.11 [MEDIUM] Popular LLMs (S1)                                      TABLE T5
--------------------------------------------------------------------------------
T5
+-----------+----------------+----------------+----------------+----------------+
| Aspect    | GPT (3/3.5/4)  | FLAN-T5        | LLaMA-2        | Mistral/Mixtral|
+-----------+----------------+----------------+----------------+----------------+
| By        | OpenAI         | Google         | Meta           | Mistral AI     |
| Arch.     | Decoder-only   | Encoder-decoder| Decoder-only   | Decoder-only;  |
|           |                |                |                | Mixtral = MoE  |
|           |                |                |                | 8x7B           |
| Access    | Closed, API    | Open weights   | Open weights   | Open weights   |
| Size      | GPT-3 175B,    | small..XXL     | 7B/13B/70B,    | 7B; 8x7B       |
|           | ~0.5T tokens   | (~11B)         | 2T tokens, chat|                |
| Training  | Next token +   | Multi-task     | Next token +   | Efficient      |
|           | RLHF (chat)    | instruction    | SFT+RLHF (chat)| attention      |
|           |                | tuned text2text|                |                |
| Use       | General chat,  | Light tasks,   | Self-host,     | Cheap self-host|
|           | reasoning      | labs (our NBs) | fine-tune      | strong per size|
+-----------+----------------+----------------+----------------+----------------+
Also: Falcon (TII UAE) causal decoder, 1.3B-180B, 3.5T tokens. The lab ran
quantized LLaMA-2-13B-chat (4/5-bit) on a Colab T4 - shows quantization makes
self-hosting feasible.

--------------------------------------------------------------------------------
A1.12 [HIGH] Models per modality (6 marks)
--------------------------------------------------------------------------------
(i) Text-to-Text: input text -> output text (translate, summarise, QA).
    Models: T5/FLAN-T5, BART (encoder-decoder), GPT/LLaMA/Mistral (decoder).
    Example: "Summarise: <article>" -> 3-line summary.
(ii) Image-to-Vector: image -> embedding for similarity search/retrieval.
    Models: CLIP image encoder (shared text-image space - best for cross-modal
    search), ViT, ResNet (CNN features). Example: fashion photo -> 512-d vector
    stored in FAISS (NB multimodal demo used clip-vit-base-patch32).
(iii) Audio-to-Text (ASR): Whisper (OpenAI, encoder-decoder Transformer,
    multilingual), Wav2Vec 2.0 (self-supervised speech), DeepSpeech.
    Example: call-centre recording -> transcript -> LLM summary.
Table: Modality | Input | Output | Models | Use case (write all 3 rows).
Conclusion: choose the encoder/decoder whose input-output modality matches;
these can be chained (audio->text->LLM->text).

--------------------------------------------------------------------------------
A1.13 [HIGH] Limitations of LLMs (S1)
--------------------------------------------------------------------------------
1 Hallucination - fluent but false facts. Fix: RAG, citations, low temperature.
2 Compute cost - training/inference GPUs; energy.
3 Opacity - black box; hard to explain.
4 Bias - learnt from internet data (see S6).
5 Data security/privacy - prompts sent to third-party APIs.
6 Data poisoning / prompt injection.
7 Legality/copyright - training on copyrighted data; AI is not an author, so
  pure AI output may not be copyrightable (public domain view in S1).
8 Knowledge cut-off - no real-time/private data (motivates RAG).
9 Context window limits; prompt sensitivity.

--------------------------------------------------------------------------------
A1.14 [HIGH] Prompt engineering and prompt structure
--------------------------------------------------------------------------------
Definition: Designing inputs that steer a pre-trained LLM to the desired output
WITHOUT changing its parameters (via UI or API).
Pros: no training, cheap, fast iteration. Cons (S1): needs a large capable
model; weaker for deep domain-specific tasks; uses context tokens.
Message roles (chat models):
  SYSTEM/DEVELOPER - high-priority instructions: role, rules, format, tone.
  USER             - the actual request.
  ASSISTANT        - model replies; also used to show example completions in
                     multi-turn/few-shot prompts.

--------------------------------------------------------------------------------
A1.15 [MEDIUM] Generation parameters (S1)
--------------------------------------------------------------------------------
- Max output length: cap on generated tokens (cost/latency control).
- Temperature: scales logits; low (0-0.3) = deterministic, factual; high
  (0.8-1.2) = creative/random.
- Top-p (nucleus): sample from the smallest token set whose cumulative
  probability >= p; higher p -> more tokens considered.
- Frequency (and presence) penalty: penalise repeated tokens.
Rule (S1): temperature and max length are most used; do NOT tune temperature
and top-p together. Customer support: temperature ~0.2; poem: ~0.9.

--------------------------------------------------------------------------------
A1.16 [HIGH] Prompt design guidelines and lifecycle                 DIAGRAM D3
--------------------------------------------------------------------------------
Guidelines (S1): (1) give a ROLE/persona, (2) CLEAR, specific instructions,
(3) specify OUTPUT characteristics - length, structure, tone, format (JSON,
bullets), (4) provide REFERENCE context/data, (5) give examples, (6) state
what to do when unsure, (7) delimit inputs.

D3  PROMPT LIFECYCLE (iterative)
   +-------------------+     +---------------------+     +----------------+
   | Gather requirements|--->| Write / refine prompt|--->| Run on test set|
   | (task, users, fmt) |    | (role, instr, format,|    | (LLM output)   |
   +-------------------+     |  examples, context)  |    +-------+--------+
            ^                +---------------------+             |
            |                                                    v
   +--------+---------+                               +---------------------+
   | Deploy + monitor |<------- good enough ----------| Evaluate (accuracy, |
   | (logs, feedback) |                               | format, safety)     |
   +------------------+         not good -> refine ---+---------------------+

--------------------------------------------------------------------------------
A1.17 [HIGH] Zero-shot vs One-shot vs Few-shot prompting                TABLE T6
--------------------------------------------------------------------------------
Zero-shot: instruction only, no examples. S1 example: "Classify the sentiment
of this review: 'Battery died in a day'" -> negative.
One-shot: exactly one solved example. Few-shot: 2-5 solved examples
(in-context learning; S1 example: extract products from reviews ->
[Keyboard, PC]); "gold examples" chosen carefully improve accuracy.
T6
+---------------+----------------+-------------------+---------------------------+
| Aspect        | Zero-shot      | One-shot          | Few-shot                  |
+---------------+----------------+-------------------+---------------------------+
| Examples      | 0              | 1                 | 2-5+                      |
| Tokens/cost   | Lowest         | Low               | Higher                    |
| Format control| Weak           | Moderate          | Strong, consistent        |
| Best for      | Simple, common | Show format once  | Custom labels/style, edge |
|               | tasks          |                   | cases                     |
| Risk          | Inconsistent   | Overfits the one  | Bias to examples, context |
|               | output         | example           | usage, latency            |
+---------------+----------------+-------------------+---------------------------+

--------------------------------------------------------------------------------
A1.18 [HIGH] Chain-of-Thought vs Prompt Chaining; other techniques     TABLE T7
--------------------------------------------------------------------------------
CoT: ask the model to reason step by step inside ONE prompt before answering
("Let's think step by step"). S1 example: phone complaint -> reason -> JSON
{phone_model, phone_price, complaint_desc, refund_expected}.
Prompt chaining: break a task into SEVERAL prompts; output of one feeds the
next (e.g., extract -> classify -> draft reply).
T7
+----------------+-------------------------------+-------------------------------+
| Aspect         | Chain-of-Thought              | Prompt chaining               |
+----------------+-------------------------------+-------------------------------+
| Calls          | One LLM call                  | Multiple sequential calls     |
| Where reasoning| Inside the response           | Across pipeline stages        |
| Debugging      | Hard (one blob)               | Easy - inspect each stage     |
| Cost/latency   | Lower                         | Higher                        |
| Best for       | Math, logic, multi-step       | Complex workflows, tool use,  |
|                | reasoning                     | validation between steps      |
+----------------+-------------------------------+-------------------------------+
Others (S1): role prompting, system prompting, structured prompting (JSON
schema), RAG prompting (inject retrieved context), classification prompting.

--------------------------------------------------------------------------------
A1.19 [HIGH] API-based vs Self-hosted LLMs                             TABLE T8
--------------------------------------------------------------------------------
API: call a hosted model (GPT-4o, Claude, Gemini) over HTTPS.
Self-hosted: run open weights (LLaMA, Mistral, Qwen) on own GPUs with
vLLM/Ollama/llama.cpp (OpenAI-compatible servers), via Hugging Face.
T8
+--------------+-----------------------------+--------------------------------+
| Factor       | API-based                   | Self-hosted                    |
+--------------+-----------------------------+--------------------------------+
| Setup        | Easy, fast integration      | Needs GPUs, MLOps skills       |
| Latency      | Network RTT + provider queue| Low network latency (on-prem),|
|              | ; rate limits               | depends on own GPU capacity    |
| Scalability  | Elastic (provider), quotas  | Manual: add GPUs, autoscale    |
| Updates      | Provider updates silently;  | You control versions; must     |
|              | model drift; pin versions   | patch/upgrade yourself         |
| Cost         | Pay per token (OPEX)        | Fixed infra + maintenance      |
|              | good at low volume          | cheaper at high steady volume  |
| Privacy      | Data leaves org             | Full data control              |
| Customise    | Limited (prompt, some FT)   | Full fine-tuning/LoRA          |
| Example      | GPT API                     | LLaMA / Mistral on vLLM        |
+--------------+-----------------------------+--------------------------------+
Decision rule: low/variable volume + speed to market -> API; sensitive data,
high steady volume, need customisation -> self-host; hybrid common.

--------------------------------------------------------------------------------
A1.20 [MEDIUM] Evaluating LLMs - benchmarks (S1)
--------------------------------------------------------------------------------
"Evaluation is more art than science." Open LLM Leaderboard benchmarks:
 - ARC: grade-school science multiple-choice reasoning.
 - HellaSwag: commonsense sentence completion.
 - MMLU: 57 subjects knowledge (Massive Multitask Language Understanding).
 - TruthfulQA: avoids common misconceptions / falsehoods.
Caution: high leaderboard score != good for your task (contamination,
narrow format). Use task-specific evaluation.

--------------------------------------------------------------------------------
A1.21 [MEDIUM] Open-ended evaluation metrics
--------------------------------------------------------------------------------
- Human evaluation: gold standard, costly.
- BLEU: n-gram PRECISION vs reference (translation).
- ROUGE: n-gram RECALL/overlap (ROUGE-1, -2, -L), 0-1; good for EXTRACTIVE
  summaries.
- BERTScore: cosine similarity of contextual embeddings, 0-1; captures
  meaning -> ABSTRACTIVE summaries/paraphrases.
- LLM-as-judge: a second LLM scores output against criteria/rubric
  (e.g., faithfulness 1-5). Flow: LLM1 output -> LLM2 + rubric -> score.
  Risks: judge bias, verbosity bias, self-preference.
- SummEval dimensions: fluency, coherence, relevance, faithfulness (consistency)
  , aspect coverage.
- Perplexity: exp(average negative log-likelihood); lower = better LM fit.

--------------------------------------------------------------------------------
A1.22 [MEDIUM] GenAI application stack and LangChain (S1)
--------------------------------------------------------------------------------
Layer 1 Foundation: hardware (Nvidia, Azure) + models (OpenAI, Anthropic, Meta)
Layer 2 Data: databases/vector DBs (PostgreSQL, Pinecone), pipelines
        (Databricks, Nomic)
Layer 3 Tooling: prompt/agent frameworks (LangChain, CrewAI), monitoring
        (LangSmith, Weave), integration/routing (OpenRouter, Martian)
LangChain (Harrison Chase): framework to compose LLM apps -
load -> split -> store (embed) -> retrieve -> generate -> conversation memory.
Other providers: Semantic Kernel, Vertex AI, Fixie.

--------------------------------------------------------------------------------
A1.23 [MEDIUM] Use cases (S1)
--------------------------------------------------------------------------------
Retail: virtual try-on, shopping assistant, product personalisation.
Healthcare: drug discovery, documentation bots, personalised treatment,
medical image synthesis. Tech: code generation, synthetic data, marketing
campaigns, virtual workspaces. Creative: art, music, writing; architecture;
science; recommender systems.

--------------------------------------------------------------------------------
MODULE 1 SCENARIO VARIATIONS
--------------------------------------------------------------------------------
A1.S1 [HIGH] Vague customer-support prompts -> zero-shot clarity + few-shot.
  -> Fully solved in Part 8, M-Q1(c).
A1.S2 [HIGH] API vs self-hosted for real-time chatbot vs batch summarisation.
  -> Part 8, M-Q1(d).
A1.S3 [MEDIUM] "Bank wants an internal chatbot over confidential loan files.
  API or self-hosted?" Understand: sensitive PII, regulatory. Problem: data
  leaving org. Concept: self-hosted open model (LLaMA/Mistral) + RAG.
  Solution: quantized 7-13B model on vLLM in private cloud, RAG over loan
  policies, access control. Justify: privacy, audit, version pinning.
  Trade-off: GPU cost, MLOps team, possibly lower quality than GPT-4.
A1.S4 [MEDIUM] "Model gives different answers each time for invoice
  extraction." Problem: high temperature + unstructured prompt. Fix:
  temperature 0-0.2, structured JSON schema prompt, few-shot gold examples,
  output validation. Trade-off: less diversity (fine for extraction).
A1.S5 [MEDIUM] "Choose metric for summarisation system." Extractive -> ROUGE;
  abstractive -> BERTScore + LLM-as-judge on faithfulness; final human
  evaluation sample using SummEval dimensions.
A1.S6 [MEDIUM] "Math word problems answered wrongly." Use CoT ("think step by
  step"), or prompt chaining with a calculator tool; few-shot CoT exemplars.

################################################################################
PART 4 - MODULE 2: FINE-TUNING, PEFT, LoRA/QLoRA, ALIGNMENT (RLHF, DPO, GPO)
################################################################################

--------------------------------------------------------------------------------
A2.1 [MEDIUM] Why fine-tune? Prompting vs fine-tuning vs pre-training
--------------------------------------------------------------------------------
Pre-training: learn general language from trillions of tokens (self-supervised)
Fine-tuning: continue training on a smaller task/domain dataset (supervised)
to specialise behaviour, format, domain vocabulary.
Prompting: no weight change. Fine-tune when prompting cannot reach required
accuracy/format/style, prompts get too long, or a small cheap model must
match a large one on one task.
Lab (NB SFT): distilgpt2 fine-tuned on 3 "Question:..Answer:.." pairs, labels
= input_ids (causal LM), 5 epochs -> fluent but inaccurate answer: shows that
tiny data teaches FORMAT, not knowledge.

--------------------------------------------------------------------------------
A2.2 [HIGH] Memory cost of full fine-tuning (S2)
--------------------------------------------------------------------------------
Per parameter (mixed precision, Adam): weights 2 B + gradients 2 B + optimizer
states 8 B (Adam momentum + variance) = 12 bytes/param (+ activations).
65B model: 65e9 x 12 = 780 GB -> ~17 data-centre GPUs (48 GB class).
QLoRA: ~4 bit weights + ~0.4 grad + ~0.8 optimizer + ~0.4 adapters ~ 5.2 bits
/param -> 65B fits in ~42 GB = ONE GPU.
7B full FT: 84 GB vs 13B: 156 GB -> impossible on a 16 GB card.

--------------------------------------------------------------------------------
A2.3 [HIGH] PEFT vs Full fine-tuning (3 marks)                          TABLE T9
--------------------------------------------------------------------------------
Definition: Parameter-Efficient Fine-Tuning freezes (almost) all pre-trained
weights and trains a small number of new or selected parameters (often
<1%), reaching near full-FT quality.
Problems PEFT solves: GPU memory, compute time, storage of one full copy per
task, catastrophic forgetting, overfitting on small data.
T9
+-----------------+-------------------------------+-----------------------------+
| Aspect          | Full fine-tuning              | PEFT                        |
+-----------------+-------------------------------+-----------------------------+
| Trainable params| 100%                          | ~0.01% - 1%                 |
| Memory          | 12 B/param (780 GB for 65B)   | Grad/optim only for small set|
| Storage/task    | Full model copy (GBs)         | Small adapter (MBs)         |
| Forgetting      | High risk                     | Low (base frozen)           |
| Data needed     | Larger                        | Works with small data       |
| Quality         | Best possible                 | Near full FT, sometimes =   |
| Multi-task      | Many big copies               | Swap adapters on one base   |
+-----------------+-------------------------------+-----------------------------+
Why critical for LLaMA (7B-70B): full FT of 13B needs ~156 GB; PEFT/QLoRA
allows a single consumer/T4/A10 GPU, cheap per-customer adapters.

--------------------------------------------------------------------------------
A2.4 [MEDIUM] PEFT families (S2)                                       TABLE T10
--------------------------------------------------------------------------------
1 Subset/selective: train only top-K layers (or biases); gradients flow
  only through K layers.
2 Adapters: small bottleneck FFN (down d->r, nonlinearity, up r->d) with a
  residual, inserted in each Transformer block. Adds inference latency
  (extra sequential layers).
3 Prompt tuning (soft prompts): learn k virtual token EMBEDDINGS prepended
  to input; model frozen. NB: flan-t5-small, 10 virtual tokens -> 10,240
  trainable params of 76.97M (0.0133%).
4 Prefix tuning: learn virtual key/value vectors at EVERY layer;
  reparameterised P = MLP(P') for stable training. NB: 81,920 params
  (0.1063%). Both reduce usable sequence length.
5 LoRA (reparameterisation) - see A2.5.
T10
+-------------+------------------+------------------+------------------+-------------------+
| Aspect      | Adapter          | Prompt tuning    | Prefix tuning    | LoRA              |
+-------------+------------------+------------------+------------------+-------------------+
| What trained| Bottleneck layers| Input soft-token | Per-layer K/V    | Low-rank BA added |
|             | inside blocks    | embeddings       | prefixes         | to weight matrices|
| Params      | ~0.5-5%          | Tiny (~0.01%)    | Small (~0.1%)    | ~0.1-1%           |
| Inference   | Extra latency    | Longer sequence  | Longer sequence  | NO extra latency  |
| cost        |                  |                  |                  | (merge BA into W) |
| Seq. length | Unchanged        | Reduced          | Reduced          | Unchanged         |
| Stability   | Good             | Weak on small    | Non-monotonic,   | Stable, strong    |
|             |                  | models           | needs MLP reparam|                   |
| Quality     | Good             | Lower (small LM) | Moderate         | ~Full FT          |
+-------------+------------------+------------------+------------------+-------------------+

--------------------------------------------------------------------------------
A2.5 [HIGH] LoRA - principle (2-6 marks)                             DIAGRAM D4
--------------------------------------------------------------------------------
Definition: Low-Rank Adaptation (Hu et al., 2021) freezes pre-trained weight
W0 (d x k) and learns the update as a product of two low-rank matrices:
     DeltaW = B A,   B in R^(d x r),  A in R^(r x k),  r << min(d,k)
     h = W0 x + (alpha/r) B A x
Rank: full rank = min(m,n); a low-rank matrix has r << min(m,n).
Motivation (S2): weight updates have LOW INTRINSIC DIMENSION, so a rank-r
update captures the task change; prefix tuning is hard to optimise and
adapters add latency.
Initialisation: A random Gaussian, B = 0 -> DeltaW = 0 at start (training
begins exactly at the pre-trained model).
Param saving: d = k = 4096, r = 8 -> full 16.7M vs LoRA 2*4096*8 = 65,536
(~0.4%).

D4  LoRA
             x (d_in)
             |
     +-------+---------------+
     |                       |
 +---v-------------+   +-----v-----+
 | W0 (frozen)     |   | A (r x k) |  trainable, random init
 | d x k           |   +-----+-----+
 +---+-------------+         |  r-dim bottleneck
     |                 +-----v-----+
     |                 | B (d x r) |  trainable, zero init
     |                 +-----+-----+
     |                       | x (alpha/r)
     +---------(+)-----------+
               |
               h = W0x + (alpha/r)BAx
 After training: W = W0 + (alpha/r)BA merged -> no extra inference latency.

Why small adapters instead of all weights: (1) far fewer trainable params ->
less gradient/optimizer memory; (2) base knowledge preserved (no forgetting);
(3) tiny checkpoints (MBs), swap per task; (4) mergeable -> zero latency;
(5) works with small data.
Cons: rank choice matters; slightly below full FT on very different domains.

--------------------------------------------------------------------------------
A2.6 [MEDIUM] Where to apply LoRA and results (S2)
--------------------------------------------------------------------------------
GPT-3 175B, fixed budget 18M params (~35 MB in FP16):
 - Wq only or Wk only: worse; Wq+Wv (r=4): WikiSQL 73.7, MNLI 91.3;
   Wq,Wk,Wv,Wo all at r=2: 73.7 / 91.7.  => adapting more matrices at lower
   rank beats one matrix at high rank; even r=1 sometimes enough.
Original paper applied LoRA to attention weights; it can be applied to any
linear layer (MLP too - common today).
Results: matches or exceeds full FT on GLUE/WikiSQL/SAMSum with ~10,000x fewer
trainable params and ~3x less GPU memory (LIT numbers).

--------------------------------------------------------------------------------
A2.7 [HIGH] QLoRA (3-4 marks)                                        DIAGRAM D5
--------------------------------------------------------------------------------
Definition: Quantized LoRA (Dettmers et al., 2023) = load the frozen base
model in 4-bit precision and train LoRA adapters in 16-bit (BF16); gradients
are back-propagated THROUGH the frozen 4-bit weights into the adapters.
Techniques:
 1 4-bit NormalFloat (NF4) (S2): quantization levels placed at quantiles of a
   normal distribution -> information-theoretically optimal for normally
   distributed weights; better than plain INT4/FP4.
 2 Paged optimizers (S2): optimizer states paged between GPU and CPU RAM
   (NVIDIA unified memory) to survive memory spikes -> avoids OOM.
 3 Double quantization [ADDITIONAL - from QLoRA paper, not in slides]:
   quantize the quantization constants themselves (saves ~0.37 bit/param).
 Computation: weights de-quantized to BF16 on-the-fly for matmul.

D5  QLoRA
   Input --> [ Base LLM weights : 4-bit NF4, FROZEN ] (GPU)
                 |  dequantize to BF16 per layer
                 +-----(+)<---- [ LoRA A,B adapters BF16, TRAINABLE ]
                 |
              Output ---> compare with ground truth ---> Loss
                                                          |
     backprop through frozen 4-bit base  <----------------+
     only adapters updated; optimizer states PAGED GPU<->CPU

Results (LIT): 65B fine-tuned on one 48 GB GPU; Guanaco reached ~99% of
ChatGPT on Vicuna benchmark (paper claim).

--------------------------------------------------------------------------------
A2.8 [HIGH] LoRA vs QLoRA; when to choose                             TABLE T11
--------------------------------------------------------------------------------
T11
+------------------+---------------------------+-------------------------------+
| Aspect           | LoRA                      | QLoRA                         |
+------------------+---------------------------+-------------------------------+
| Base precision   | 16-bit (FP16/BF16) frozen | 4-bit NF4 frozen              |
| Memory           | Moderate (13B ~26 GB base)| Very low (13B ~7-8 GB base)   |
| Speed            | Fast                      | Slides say "faster"; in       |
|                  |                           | practice ~slower/step due to  |
|                  |                           | de-quantization overhead      |
| Accuracy         | ~Full FT                  | ~LoRA (tiny loss)             |
| Extra techniques | none                      | NF4, paged optimizer, (double |
|                  |                           | quantization)                 |
| Hardware         | High-end GPU (A100)       | Consumer GPU (T4, RTX 16-24GB)|
| Cost             | Higher                    | Lowest                        |
+------------------+---------------------------+-------------------------------+
Choose QLoRA: limited VRAM (<= 24 GB) with >= 7B models; cost-sensitive;
prototyping; many experiments. Choose LoRA: enough GPU memory, need max
accuracy & training speed, model already small.

--------------------------------------------------------------------------------
A2.9 [HIGH] PEFT hyperparameters (S2)
--------------------------------------------------------------------------------
- Learning rate: PEFT uses higher LR than full FT (LoRA 1e-4 to 3e-4; full FT
  ~1e-5); too high -> divergence; use warmup + cosine/linear decay. (S2 says
  "smaller" relative to pre-training.)
- Rank r: capacity of adapter (4-64). Higher = more expressive, more memory,
  more overfitting risk.
- Alpha: scaling alpha/r of update; common alpha = 2r. Higher alpha = larger
  effective step of adapter.
- LoRA dropout: 0.05-0.1 regularises on small data.
- Batch size + gradient accumulation: effective batch = per-device x accum
  steps; small per-device batch saves memory.
- Epochs: 1-3 for instruction tuning; more -> overfitting.
- Target modules: q,v (minimum) or all linear layers.
- Memory tricks: gradient checkpointing, BF16, 8-bit/paged AdamW, shorter
  max sequence length.

--------------------------------------------------------------------------------
A2.10 [MEDIUM] Training metrics (S2)
--------------------------------------------------------------------------------
Training loss down = learning; validation loss rising while training loss
falls = OVERFITTING -> early stop, lower epochs/LR, more dropout/data.
Learning curves; task metrics (accuracy, F1, BLEU/ROUGE); perplexity;
qualitative checks of sample outputs. NB: prompt-tuning demo loss 16.83 after
1 epoch on 200 IMDB samples with poor output = undertrained.

--------------------------------------------------------------------------------
A2.11 [HIGH] Alignment and HHH (S3)
--------------------------------------------------------------------------------
Alignment: making model behaviour consistent with human intentions and values
- Helpful, Honest, Harmless (HHH).
Why needed - pre-training objective (next token) != user intent. Misaligned
models: toxic/harmful content, hallucination, poor complex instruction
following, sycophancy (agreeing with user), vulnerable to adversarial/
jailbreak prompts.
Pre-training: knowledge, no instruction following. Instruction FT (SFT):
follows instructions but limited by demo coverage; cannot express "A is
better than B"; does not teach refusals well. -> RLHF.

--------------------------------------------------------------------------------
A2.12 [HIGH] RLHF pipeline: SFT -> Reward Model -> PPO (6 marks)  D6, TABLE T12
--------------------------------------------------------------------------------
D6  RLHF
 STEP 1 SFT                 STEP 2 REWARD MODEL           STEP 3 PPO
 +-------------------+      +-----------------------+     +----------------------+
 | Prompts + human-  |      | Prompt -> SFT model   |     | Prompt from dataset  |
 | written ideal     |      | generates 2..K answers|     |        |             |
 | answers           |      | Humans RANK them      |     |  Policy (from SFT)   |
 |        |          |      |  (accepted > rejected)|     |  generates response y|
 | Pre-trained LLM   |      |        |              |     |        |             |
 | fine-tuned (sup.) |      | Train RM: LLM + scalar|     |  Frozen RM -> r(x,y) |
 |        |          |      | head, pairwise loss   |     |  Frozen SFT ref ->KL |
 |   SFT model ------+----->|   Reward Model -------+---->|  reward = r - b*KL   |
 +-------------------+      +-----------------------+     |  Critic -> advantage |
                                                          |  clipped update      |
                                                          |  -> Aligned model    |
                                                          +----------------------+
T12
+-------------+------------------------+-------------------------+---------------------------+
| Aspect      | SFT                    | Reward Modelling        | PPO (RL)                  |
+-------------+------------------------+-------------------------+---------------------------+
| Data        | Prompt + ideal answer  | Prompt + chosen/rejected| Prompts only (online      |
|             | (demonstrations)       | (human rankings)        | generation)               |
| Learns      | Instruction following  | Scalar score of quality | Policy maximising reward  |
| Loss        | Cross-entropy (next    | -log sigmoid(s_c - s_r) | Clipped surrogate + value |
|             | token)                 |                         | loss, KL penalty          |
| Output      | SFT model              | Reward model            | Aligned chat model        |
| Cost        | Writing answers costly | Ranking cheaper         | Compute heavy, unstable   |
+-------------+------------------------+-------------------------+---------------------------+
Why multi-stage (ChatGPT, Claude): pre-training gives knowledge; SFT gives
format/instruction following but only covers demonstrated prompts; humans can
more easily COMPARE than WRITE answers -> RM generalises preferences to any
prompt; PPO optimises the policy on unlimited prompts against this learned
preference while KL keeps it close to SFT. Each stage fixes the previous
stage's limit.
Role of human preferences: they are the training signal for "good" -
ranking encodes helpfulness, honesty, safety, tone; RM converts them into a
differentiable reward; quality of annotators/guidelines directly determines
model values (and biases - S6).

--------------------------------------------------------------------------------
A2.13 [MEDIUM] SFT details (S3)
--------------------------------------------------------------------------------
Human labelers write prompt-response demonstrations; model trained with
next-token loss on responses. Limits: costly expert writing; prompt space is
vast; implicit knowledge (what NOT to say) hard to demonstrate; model only
imitates, cannot rank.

--------------------------------------------------------------------------------
A2.14 [HIGH] Reward model (S3, NB)
--------------------------------------------------------------------------------
Architecture: copy of instruction-tuned (SFT) model with LM head replaced by a
regression/"quality classification" head -> one scalar.
Data: (prompt, accepted, rejected). Requirement: score(accepted) >
score(rejected) (S3 example 3 vs -1; "benefits of exercise" A > B).
Loss (Bradley-Terry pairwise): L = -log sigma( r(x,y_c) - r(x,y_r) ).
NB: distilbert num_labels=1, AdamW 5e-5, 3 epochs, loss 0.706 -> 0.581;
good answer 0.13 vs bad -0.10 (ranking learned).

--------------------------------------------------------------------------------
A2.15 [HIGH] PPO in RLHF (S3)
--------------------------------------------------------------------------------
Objective:  maximise  E[ r_phi(x,y) ] - beta * KL( pi_theta(y|x) || pi_SFT(y|x) )
Four models: (1) Policy/actor (trainable, init SFT); (2) Reference SFT
(frozen, for KL); (3) Reward model (frozen); (4) Value/critic (trainable,
init from RM or SFT) - predicts expected reward for advantage.
Loop: 1 Rollout: sample prompts, generate responses, store log-probs.
2 Evaluate: reward = RM score - beta*KL per token. 3 Advantage via GAE
(Generalised Advantage Estimation) using critic. 4 Actor update with CLIPPED
ratio: L = min( ratio*A, clip(ratio,1-eps,1+eps)*A ), eps~0.2 -> no huge
policy jumps. 5 Critic update with MSE. 6 Repeat.
KL penalty prevents reward hacking and language drift. Used for ChatGPT
(Nov 2022).
NB caveat: lab "PPO" was a simplified reward-weighted update with a mock
rule-based reward (+1 if >10 words, +2 for "good/great/helpful"), no KL:
avg reward rose 1.0 -> 2.0 but text became repetitive -> classic reward
hacking demonstration.

--------------------------------------------------------------------------------
A2.16 [MEDIUM] RLHF/PPO hyperparameters (S3)
--------------------------------------------------------------------------------
Policy LR 1e-6 to 5e-5 (very small) | Value LR 1e-5 to 1e-4 (slightly higher)
Rollout batch 64-1024 | Mini-batch 4-64 | PPO epochs per batch 2-10 |
KL beta 0.01-0.2: low -> more exploration but instability/reward hacking;
high -> stays near SFT, little improvement. Adaptive KL adjusts beta to hit
a target KL. Clip eps ~0.2.

--------------------------------------------------------------------------------
A2.17 [MEDIUM] Human preference workflow; success stories (S3)
--------------------------------------------------------------------------------
Workflow: collect prompts -> generate multiple outputs -> humans rank/compare
-> train RM -> optimise policy -> evaluate -> repeat.
Benefits: captures nuance, aligns with values, scalable relative to writing.
ChatGPT: SFT + RM + PPO. Claude (Anthropic): Constitutional AI - model
critiques and revises its own answers using a written constitution of
principles, and AI feedback (RLAIF) replaces much human labeling. Gemini:
uses RLHF-style tuning (listed in slides).

--------------------------------------------------------------------------------
A2.18 [HIGH] RLHF challenges (S3)
--------------------------------------------------------------------------------
Reward hacking (policy exploits RM flaws - long verbose answers), training
instability (4 models, sensitive hyperparameters), scaling human feedback
(cost), annotation fatigue/inconsistency, annotator bias, compute cost.

--------------------------------------------------------------------------------
A2.19 [HIGH] DPO - Direct Preference Optimization                     DIAGRAM D7
--------------------------------------------------------------------------------
Definition: DPO (Rafailov et al., 2023) aligns a model directly on preference
pairs with a simple classification-style loss - NO separate reward model and
NO online RL sampling.
Loss: L = -log sigma( beta * [ log pi_theta(C|P)/pi_ref(C|P)
                               - log pi_theta(R|P)/pi_ref(R|P) ] )
(C = chosen, R = rejected; log-probs = sum of token log-probs.)
D7  DPO
   (Prompt P, Chosen C)   (Prompt P, Rejected R)
          |                     |
   +------v---------------------v------+     +----------------------------+
   | Trainable policy (init SFT)  theta|     | Frozen reference (SFT) ref |
   | logp(C|P), logp(R|P)              |     | logp(C|P), logp(R|P)       |
   +-----------------+-----------------+     +-------------+--------------+
                     | LogOdds_theta = logp(C)-logp(R)     | LogOdds_ref
                     +-----------------+-------------------+
                                       v
                 DPO loss = -log sigma( beta (LogOdds_theta - LogOdds_ref) )
                                       |
                          update theta: raise P(C), lower P(R)
Pros: simple, stable, cheap (2 models, offline). Cons: offline data only (no
exploration), can overfit small data, sensitive to beta.
NB: TRL DPOTrainer, distilgpt2, 5 pairs, 12 epochs, lr 1e-4, beta 0.05 ->
degenerate "ooo..." output = overfitting: tiny data + high LR + many epochs
+ low beta (weak anchor to reference).

--------------------------------------------------------------------------------
A2.20 [MEDIUM] GPO/GRPO; PPO vs DPO vs GPO/GRPO                       TABLE T13
--------------------------------------------------------------------------------
Professor's GPO/GRPO (S3): sample prompts -> generate MULTIPLE responses
(A,B,C) -> rank (human / AI / rules) -> form pairwise preferences ->
directly optimise log-probs so P(preferred) > P(rejected) without a separate
reward model -> iterate. Advantages: less reliance on RM, simpler, more stable.
TERMINOLOGY NOTE [ADDITIONAL]: In literature GRPO = Group Relative Policy
Optimization (DeepSeekMath 2024): sample a GROUP of G responses per prompt,
score each with a reward (often rule-based, e.g. correct math answer),
advantage = (r_i - mean(group)) / std(group); PPO-style clipped update + KL,
but NO value/critic network. Write the slide version first, then this note.
T13
+-------------+------------------------+-----------------------+-------------------------+
| Aspect      | PPO (RLHF)             | DPO                   | GPO/GRPO                |
+-------------+------------------------+-----------------------+-------------------------+
| Reward model| Required (frozen)      | Not needed (implicit) | Slides: not needed;     |
|             |                        |                       | GRPO: reward fn/rules   |
| Critic      | Required               | No                    | No (group baseline)     |
| Online RL   | Yes (rollouts)         | No (offline pairs)    | Yes, group sampling     |
| Data        | Prompts + RM           | Chosen/rejected pairs | Multiple ranked/scored  |
|             |                        |                       | responses per prompt    |
| Stability   | Low, many hyperparams  | High                  | Higher than PPO         |
| Compute     | Highest (4 models)     | Lowest (2 models)     | Medium                  |
| Used in     | ChatGPT, InstructGPT   | Zephyr, LLaMA-3 tuning| DeepSeek-Math/-R1       |
+-------------+------------------------+-----------------------+-------------------------+

--------------------------------------------------------------------------------
A2.21 [HIGH] RAG vs Fine-tuning                                       TABLE T14
--------------------------------------------------------------------------------
T14
+----------------+-------------------------------+-------------------------------+
| Aspect         | RAG                           | Fine-tuning (PEFT)            |
+----------------+-------------------------------+-------------------------------+
| Changes        | Context at inference          | Model weights                 |
| Knowledge      | Fresh, private, updatable by  | Frozen at training time       |
|                | re-indexing                   |                               |
| Best for       | Facts, documents, citations   | Style, format, domain language|
|                |                               | , task behaviour              |
| Hallucination  | Reduced, grounded + citations | Not solved                    |
| Cost           | Vector DB + longer prompts    | GPU training                  |
| Latency        | + retrieval step              | None extra                    |
| Explainability | Show sources                  | Opaque                        |
+----------------+-------------------------------+-------------------------------+
Rule: "RAG for knowledge, fine-tuning for behaviour"; combine both for
production domain assistants.

--------------------------------------------------------------------------------
MODULE 2 SCENARIO VARIATIONS
--------------------------------------------------------------------------------
A2.S1 [HIGH] 13B LLaMA, 16 GB VRAM, faster convergence -> Part 8, M-Q2(c).
A2.S2 [HIGH] "After PPO, chatbot writes very long flattering answers with high
  reward." Problem: reward hacking (RM favours length/praise words; NB demo
  showed same). Concept: KL penalty, RM robustness. Fix: raise beta (e.g.
  0.02 -> 0.1) / adaptive KL; add length-normalised reward; retrain RM with
  adversarial pairs (long-but-wrong as rejected); human eval. Trade-off:
  higher beta -> less improvement over SFT.
A2.S3 [MEDIUM] "DPO model outputs gibberish on 5 pairs." Problem: overfitting.
  Fix: more/diverse pairs (thousands), LR 1e-4 -> 5e-7..5e-6, epochs 12 ->
  1-3, beta 0.05 -> 0.1-0.5, validation monitoring. Trade-off: slower.
A2.S4 [MEDIUM] "Company has 50 tasks on one LLaMA-7B." Use LoRA adapters per
  task (MBs), single base in memory, hot-swap adapters; vs 50 full copies.
A2.S5 [MEDIUM] "Validation loss rises after epoch 2." Overfitting: early stop,
  fewer epochs, lower rank, dropout 0.1, more data.
A2.S6 [MEDIUM] "Startup with no human labelers wants alignment." Use DPO on
  public preference datasets or AI feedback (Constitutional AI/RLAIF), GRPO
  with rule-based rewards for verifiable tasks. Trade-off: AI-feedback bias.

################################################################################
PART 5 - MODULE 3: RAG, EMBEDDINGS, VECTOR DATABASES, MULTIMODAL RAG
################################################################################

--------------------------------------------------------------------------------
A3.1 [HIGH] What is RAG and why is it needed? (S4)
--------------------------------------------------------------------------------
Definition: Retrieval-Augmented Generation (Lewis et al., 2020) retrieves
relevant passages from an external knowledge source at query time and adds
them to the LLM prompt so the answer is GROUNDED in that evidence.
What LLMs do not know (S4): private data (company docs), real-time data
(news, prices), hard-to-access/long-tail data; plus knowledge cut-off and
hallucination.
R = Retrieval: find relevant chunks (vector/keyword search).
A = Augmentation: insert chunks + instructions into the prompt.
G = Generation: LLM writes answer using the context (with citations).
Applications: enterprise chatbots (HR policy bot - NB), legal/medical QA,
code generation over repos, customer support.
Pros: fresh knowledge without retraining, fewer hallucinations, citations,
access control. Cons: retrieval quality limits answer, latency, context cost.

--------------------------------------------------------------------------------
A3.2 [HIGH] RAG architecture / workflow                             DIAGRAM D8
--------------------------------------------------------------------------------
D8  RAG
 OFFLINE INDEXING
  [Documents: PDF, web, DB] -> [Load] -> [Clean] -> [Chunk (+overlap,+title,
   metadata)] -> [Embedding model] -> [Vector DB index (HNSW/IVF)]
 ONLINE QUERY
  User query
     |
  [Embedding model (same!)] -> query vector
     |
  [Similarity search in Vector DB] -> top-k chunks (k=3..5)
     |
  [(Optional) Re-rank with cross-encoder, filter by threshold/metadata]
     |
  [Prompt = system instructions + context chunks + question]
     |
  [LLM] -> grounded answer + citations -> user
NB end-to-end (HR policy): TextLoader -> RecursiveCharacterTextSplitter
(chunk 200 chars, overlap 50) -> all-MiniLM-L6-v2 embeddings -> FAISS ->
retriever k=3 -> FLAN-T5-large with prompt "Answer ONLY from the context; if
not present say 'Answer not found in document'" -> "Employees are eligible for
a laptop refresh every 4 years." (grounded answer).

--------------------------------------------------------------------------------
A3.3 [MEDIUM] Information retrieval components (S4)
--------------------------------------------------------------------------------
Document collection; indexing (inverted index or vector index); query
processor (tokenise/embed/rewrite); ranking (TF-IDF, BM25, vector similarity,
learning-to-rank). Evolution: keyword search -> BERT enabled semantic search
-> LLM hallucination motivated RAG.
TF-IDF: term frequency x inverse document frequency (rare terms weigh more).
BM25: improved TF-IDF with term-frequency saturation and document-length
normalisation; strong keyword baseline.

--------------------------------------------------------------------------------
A3.4 [HIGH] Embeddings (3 marks)
--------------------------------------------------------------------------------
Definition: an embedding is a dense, fixed-length numeric vector (e.g. 384-d
for all-MiniLM-L6-v2, 768/1536-d others) representing the MEANING of text so
that semantically similar texts lie close together in vector space.
How text becomes a vector: text -> tokenizer -> Transformer encoder (e.g.
Sentence-BERT) -> contextual token vectors -> pooling (mean/CLS) ->
normalised vector. Trained with contrastive learning so paraphrases are near
and unrelated texts are far.
Example: "patient has a headache" and "person suffers head pain" -> cosine
~0.8; "stock price rose" -> ~0.1.
Retrieval use: embed chunks once; embed query; nearest vectors = relevant.
Note: query and documents MUST use the same embedding model.

--------------------------------------------------------------------------------
A3.5 [HIGH] Semantic (dense) vs keyword retrieval (4 marks)          TABLE T15
--------------------------------------------------------------------------------
T15
+----------------+-------------------------------+-------------------------------+
| Aspect         | Keyword (sparse: TF-IDF/BM25) | Dense / semantic (embeddings) |
+----------------+-------------------------------+-------------------------------+
| Matches        | Exact terms                   | Meaning                       |
| Synonyms       | Fails ("MI" vs "heart attack")| Handles                       |
| Paraphrase /   | Poor                          | Good, also cross-lingual      |
| natural queries|                               |                               |
| Exact IDs,codes| Excellent                     | Weak (rare tokens, names)     |
| Index          | Inverted index                | Vector index (HNSW)           |
| Cost           | Cheap, no GPU                 | Embedding model + vector DB   |
| Explainable    | Yes (term match)              | Less                          |
+----------------+-------------------------------+-------------------------------+
Why semantic preferred in RAG: users ask in natural language with words
different from documents; LLM needs conceptually relevant context; better
recall -> better grounded answers. Best practice: HYBRID (BM25 + dense,
fused e.g. by reciprocal rank fusion) + re-ranking.

--------------------------------------------------------------------------------
A3.6 [MEDIUM] Limitations of dense retrieval (S4)
--------------------------------------------------------------------------------
- Always returns top-k even if nothing relevant -> needs a similarity
  threshold.
- Struggles with exact phrases, numbers, codes, rare names.
- Poor on unseen/specialised domains (medical, legal) without domain
  embeddings.
- Chunking errors split facts; long docs lose detail.
Fixes: hybrid search, domain embedding models, re-ranking, thresholds,
metadata filters.

--------------------------------------------------------------------------------
A3.7 [HIGH] Chunking; one vs multiple vectors (5 marks)        D9, TABLE T16
--------------------------------------------------------------------------------
Definition: chunking = splitting documents into smaller passages before
embedding. Roles: (1) fit embedding/LLM context-window limits; (2) each vector
represents ONE focused idea; (3) retrieve only relevant passages -> less
noise, fewer tokens, better faithfulness.
Strategies (S4, NB):
 - Sentence: precise but too granular, loses context.
 - Paragraph (or 3-8 sentences): natural units, balanced.
 - Add title/heading to each chunk: restores document context.
 - Overlapping (sliding) window: e.g. 3 sentences, overlap 1 -> facts at
   boundaries kept.
 - Recursive character splitter (size 200-1000, overlap 10-20%) (NB RAG).
 - (ADDITIONAL) semantic chunking, document-structure (markdown/section) chunk.
NB chunking demo (Wikipedia "Artificial intelligence", 84,784 chars):
sentence 570 chunks, paragraph 193, overlap(3,1)+title 285. Question "Who
coined the term AI?": sentence chunks -> "Artificial Intelligence" (wrong),
paragraph -> "Marvin Minsky" (wrong), overlap+title -> "John McCarthy"
(correct). Shows context + overlap improve retrieval-answer quality.

D9  CHUNKING -> VECTOR DB
  Long document (title: "Aspirin monograph")
  +-----------------------------------------------------------+
  | Sec1 Uses ... | Sec2 Dosage ... | Sec3 Contraindications..|
  +-----------------------------------------------------------+
        | split (paragraph, overlap, prepend title)
        v
  [T:Aspirin|Uses..] [T:Aspirin|..Dosage..] [T:Aspirin|..Contraind..]
        |                 |                      |
     embed             embed                  embed
        v                 v                      v
     v1[...]           v2[...]                v3[...]   + metadata
        \_________________|______________________/      (doc, section,
                          v                              page, date)
                  VECTOR DATABASE (HNSW index)

T16
+-----------------+--------------------------------+-------------------------------+
| Aspect          | One vector per document        | Multiple vectors (chunks)     |
+-----------------+--------------------------------+-------------------------------+
| How             | Embed title/intro only, or     | Embed each chunk separately   |
|                 | average chunk embeddings       |                               |
| Coverage        | Info loss (truncation/averaging| Every section searchable      |
|                 | blurs topics)                  |                               |
| Precision       | Low for specific questions     | High, each vector one concept |
| Returned unit   | Whole doc (may overflow context| Relevant passage              |
| Index size      | Small                          | Larger (needs ANN)            |
| Good for        | Short docs, doc-level topic    | Long multi-topic docs, QA     |
|                 | classification                 |                               |
+-----------------+--------------------------------+-------------------------------+
Trade-off: too small chunks lose context; too large dilute meaning and waste
tokens -> tune size/overlap and evaluate.

--------------------------------------------------------------------------------
A3.8 [MEDIUM] Similarity / distance metrics (S4)
--------------------------------------------------------------------------------
Cosine similarity = A.B / (|A||B|) (angle; ignores length; most common for
text). Euclidean L2 = sqrt(sum (a_i-b_i)^2) (smaller = closer; FAISS
IndexFlatL2 in NB). Dot product = A.B (= cosine if normalised; fast).
Manhattan L1 = sum |a_i-b_i|.

--------------------------------------------------------------------------------
A3.9 [HIGH] k-NN: exact vs approximate (ANN) search                  TABLE T17
--------------------------------------------------------------------------------
T17
+--------------+-------------------------------+--------------------------------+
| Aspect       | Exact (brute-force / flat)    | ANN (HNSW, IVF, PQ, LSH)       |
+--------------+-------------------------------+--------------------------------+
| Method       | Compare query with ALL vectors| Search a small candidate set   |
|              |                               | via index structure            |
| Complexity   | O(N.d) per query              | ~O(log N) (HNSW)/sub-linear    |
| Accuracy     | 100% recall                   | ~95-99% recall (tunable)       |
| Speed at 1B  | Too slow                      | Milliseconds                   |
| Memory       | Only vectors                  | Vectors + index overhead       |
| Use          | Small data (<100k), ground    | Production, millions+ vectors  |
|              | truth for evaluation          |                                |
+--------------+-------------------------------+--------------------------------+

--------------------------------------------------------------------------------
A3.10 [HIGH] HNSW (6 marks)                                         DIAGRAM D10
--------------------------------------------------------------------------------
Definition: Hierarchical Navigable Small World (Malkov & Yashunin) is a
graph-based ANN index: vectors are nodes linked to near neighbours, organised
in multiple layers - sparse top layers with long-range links, dense bottom
layer (layer 0) containing all vectors. Inspired by skip lists + small-world
networks.
Build: each new vector gets a random max layer (exponentially decaying
probability); it is linked to its M nearest neighbours in each layer it
belongs to.
Search:
 1 Start at entry point in TOP layer.
 2 Greedily move to the neighbour closest to the query until no improvement.
 3 Drop to the next layer, starting from that node; repeat.
 4 At layer 0 do a beam search (size ef_search) to collect candidates.
 5 Return top-k nearest.
D10  HNSW
 Layer 2 (sparse)   E*------------------------->B
                                                |  (go down)
 Layer 1            A------C-------B------D-----F
                                          |    (go down)
 Layer 0 (all)  o-o-o-o-o-o-o-o-D-o-o-[Q-near]-o-o-o-o-o
                               greedy/beam search -> top-k
 E* = entry point; long jumps above, fine search below.
How it differs from exhaustive search: exhaustive computes distance to EVERY
vector (exact, O(N)); HNSW navigates a graph, visiting only a few hundred
nodes -> logarithmic-like time, approximate results.
Parameters: M (links per node: more = better recall, more memory),
ef_construction (build quality), ef_search (query recall vs speed).
Pros: very fast, high recall, supports incremental inserts; used in FAISS,
Milvus, Pinecone, Weaviate, Qdrant. Cons: high memory, slow build, deletions
tricky, approximate.

--------------------------------------------------------------------------------
A3.11 [MEDIUM] IVF, PQ, LSH; comparison (S4)                          TABLE T18
--------------------------------------------------------------------------------
IVF (Inverted File): k-means clusters; search only nprobe nearest clusters.
PQ (Product Quantization): split vector into sub-vectors, quantize each to a
codebook centroid -> compressed codes, approximate distances (memory saving).
LSH (Locality Sensitive Hashing): hash functions put similar vectors in the
same bucket; search bucket only.
T18
+--------+-------------------+-------------+-----------+-----------+-------------------+
| Index  | Idea              | Speed       | Recall    | Memory    | Best for          |
+--------+-------------------+-------------+-----------+-----------+-------------------+
| HNSW   | Layered graph     | Very fast   | Very high | High      | Low-latency, <~100M|
| IVF    | Cluster partitions| Fast        | Good (dep.| Medium    | Large datasets,   |
|        |                   |             | nprobe)   |           | needs training    |
| PQ     | Vector compression| Fast        | Lower     | Very low  | Billions, RAM     |
|        |                   |             |           |           | limited (IVF-PQ)  |
| LSH    | Random hashing    | Fast        | Lower in  | Medium    | Simple, theory    |
|        | buckets           |             | high dims |           | guarantees        |
+--------+-------------------+-------------+-----------+-----------+-------------------+

--------------------------------------------------------------------------------
A3.12 [MEDIUM] Vector database (S4)
--------------------------------------------------------------------------------
Definition: a database that stores embeddings + metadata and supports fast
similarity (ANN) search, plus CRUD (create, read, update, delete), metadata
filtering, persistence, scaling, access control.
Examples: Pinecone, Milvus, Weaviate, Qdrant, Chroma, pgvector; FAISS is a
library (index), not a full DB.

--------------------------------------------------------------------------------
A3.13 [MEDIUM] Re-ranking and two-stage retrieval (S4)
--------------------------------------------------------------------------------
Stage 1 (recall): fast bi-encoder/BM25 retrieves top-50/100.
Stage 2 (precision): cross-encoder reads (query, chunk) TOGETHER and outputs a
relevance score -> keep top-3/5. Other re-rankers: contextual, diversity-aware
(MMR - avoids duplicate chunks), learning-to-rank.
  Query -> [Bi-encoder/BM25 top-100] -> [Cross-encoder rerank] -> top-5 -> LLM
Trade-off: cross-encoder is accurate but slow, so only on candidates.

--------------------------------------------------------------------------------
A3.14 [MEDIUM] RAG evaluation (S4)
--------------------------------------------------------------------------------
Retrieval: Precision@k, Recall@k, MRR, MAP (needs document collection, test
queries, relevance judgements). AP = mean of precision at each relevant hit;
MAP = mean AP over queries. Slide example: AP 0.8, 1.0, 0.3 -> MAP = 2.1/3 =
0.7.
Generation: fluency, perceived utility, citation recall (are statements
supported by cited sources), citation precision (are cited sources needed /
relevant), faithfulness/groundedness (answer supported by context), answer
relevance. RAGAS: LLM-as-judge framework (faithfulness, answer relevancy,
context precision, context recall).
Grounded generation: answer only from context, cite sources, say "not found".

--------------------------------------------------------------------------------
A3.15 [MEDIUM] Advanced RAG techniques (S4)
--------------------------------------------------------------------------------
- Query rewriting: LLM rewrites vague query (adds synonyms, expands
  acronyms).
- Multi-query: generate several paraphrases, retrieve for each, merge.
- Multi-hop: answer needs chaining evidence ("CEO of company that bought X")
  -> iterative retrieve-reason-retrieve.
- Routing: send query to the right index/tool (HR DB vs finance DB vs web).
- Agentic RAG: an agent decides when/what to retrieve, checks relevance,
  re-queries (connects to Module 4).
- (ADDITIONAL) HyDE, parent-child chunks, GraphRAG, hybrid search.

--------------------------------------------------------------------------------
A3.16 [HIGH] Multimodal RAG                                    D11, TABLE T19
--------------------------------------------------------------------------------
Definition: RAG over multiple modalities (text, images, tables, audio, video):
modality encoders map content into a SHARED embedding space (e.g. CLIP),
enabling cross-modal retrieval (text query -> images and vice versa); a
multimodal LLM (GPT-4V/4o, Gemini) generates the answer.
Ingestion: OCR for scanned docs/tables, captioning images, ASR for audio.
7-step fashion workflow (S4):
D11  MULTIMODAL RAG (fashion)
 1 Query: "red summer dress like this" + photo
 2 Encode: text encoder -> t-vector ; image encoder -> i-vector
 3 Map to shared space (CLIP)
 4 Fuse: concatenate / weighted sum / attention
 5 Retrieve: ANN search over product image+text vectors (FAISS)
 6 Combine: top products + descriptions + prices as context
 7 Generate: multimodal LLM (GPT-4) explains/recommends
  [Text]--TextEnc--\                       /--> product imgs + text
                    >--[Fusion]--[Vector DB]--> [MM-LLM] --> answer
  [Image]-ImgEnc---/
Challenges (S4): compute cost; cross-modal alignment; lack of evaluation
metrics and datasets; hallucination and conflicting modalities (image says
blue, text says red).
T19
+---------------+-----------------------------+---------------------------------+
| Aspect        | Text RAG                    | Multimodal RAG                  |
+---------------+-----------------------------+---------------------------------+
| Data          | Text chunks                 | Text, images, tables, audio     |
| Encoder       | Text embedding model        | Modality encoders (CLIP, ViT,   |
|               |                             | Whisper) in shared space        |
| Retrieval     | Text->text                  | Cross-modal (text<->image)      |
| Generator     | LLM                         | Multimodal LLM (GPT-4o, Gemini) |
| Ingestion     | Split text                  | + OCR, captioning, ASR          |
| Challenges    | Chunking, relevance         | + alignment, cost, eval metrics |
+---------------+-----------------------------+---------------------------------+

--------------------------------------------------------------------------------
A3.17 [HIGH] CLIP and ViT                                       D12, TABLE T20
--------------------------------------------------------------------------------
ViT (Vision Transformer, 2021): splits image into fixed patches (16x16),
flattens + linearly embeds each patch as a "token", adds position embeddings
and a [CLS] token, passes through a Transformer encoder; [CLS] output used for
classification/embedding.
CLIP (OpenAI 2021, Contrastive Language-Image Pre-training): an image encoder
(ViT or ResNet) and a text encoder (Transformer) trained on ~400M image-caption
pairs with CONTRASTIVE loss: matching pairs' cosine similarity maximised,
non-matching minimised -> shared space. Enables zero-shot classification
("a photo of a {label}" prompts) and text<->image retrieval. NB: openai/
clip-vit-base-patch32 + FAISS fashion search.
D12  CLIP
  Images I1..IN --> [Image Encoder ViT] --> i1..iN
  Texts  T1..TN --> [Text Encoder Transf.] -> t1..tN
                 similarity matrix (cosine)
                  t1     t2   ...  tN
            i1  [i1t1]  i1t2       i1tN     maximise diagonal (true pairs)
            i2   i2t1  [i2t2]      i2tN     minimise off-diagonal
            iN   iNt1   iNt2  ... [iNtN]
  Zero-shot: image -> compare with text vectors of "a photo of a cat/dog" ->
  highest = label.
T20
+--------------+-----------------------------+---------------------------------+
| Aspect       | ViT                         | CLIP                            |
+--------------+-----------------------------+---------------------------------+
| Type         | Image encoder architecture  | Dual-encoder model (image+text) |
| Training     | Supervised image labels     | Contrastive image-text pairs    |
| Modalities   | Image only                  | Image + text, shared space      |
| Output       | Class / image embedding     | Aligned image & text embeddings |
| Zero-shot    | No                          | Yes (text prompts as classes)   |
| Relation     | Can be CLIP's image encoder | Uses ViT/ResNet inside          |
+--------------+-----------------------------+---------------------------------+

--------------------------------------------------------------------------------
MODULE 3 SCENARIO VARIATIONS
--------------------------------------------------------------------------------
A3.S1 [HIGH] Medical aspirin RAG pipeline + failure -> Part 8, M-Q3(c).
A3.S2 [MEDIUM] "HR bot answers questions not in the handbook." Problem:
  hallucination when no relevant chunk. Fix: grounding prompt "answer only
  from context, else 'not found'" (as in NB), similarity threshold, low
  temperature, citations, faithfulness evaluation (RAGAS).
A3.S3 [MEDIUM] "Search for part number 'XJ-4402' fails." Dense retrieval weak
  on exact codes -> hybrid BM25 + dense, metadata filter.
A3.S4 [MEDIUM] "Latency high with 50M vectors using flat index." Switch to
  HNSW (or IVF-PQ if RAM-limited); tune ef_search; cache frequent queries.
  Trade-off: small recall loss.
A3.S5 [MEDIUM] "Answers miss facts spanning two paragraphs." Overlapping
  windows, larger chunks, parent-document retrieval, multi-hop.
A3.S6 [MEDIUM] "E-commerce: find products from a customer photo." Multimodal
  RAG with CLIP image embeddings + text metadata, FAISS, MM-LLM generation;
  challenges: alignment, conflicting colours, evaluation (Recall@k + human).

################################################################################
PART 6 - MODULE 4: AI AGENTS AND AGENTIC AI
################################################################################

--------------------------------------------------------------------------------
A4.1 [HIGH] What is an AI agent? (S5)
--------------------------------------------------------------------------------
Definition: an agent is a system that PERCEIVES its environment, REASONS/
PLANS, and ACTS (via tools) autonomously to achieve a GOAL, observing results
and adapting. (Classic example: self-driving car - sensors -> plan -> steer.)
GenAI agent properties: autonomy, perception, action, goal-orientation.
Agent = LLM (brain: planning/reasoning) + Tools (hands: actions) + Memory
+ feedback loop. Actions are READ-only (search, DB query) or WRITE (send
email, refund, update DB) - write actions need more control.

--------------------------------------------------------------------------------
A4.2 [HIGH] Agent vs traditional LLM (3 marks)                        TABLE T21
--------------------------------------------------------------------------------
T21
+----------------+-----------------------------+--------------------------------+
| Aspect         | LLM                         | AI Agent                       |
+----------------+-----------------------------+--------------------------------+
| Behaviour      | Single prompt -> text reply | Goal -> multi-step plan -> acts|
| Tools          | None (parametric knowledge) | Search, calculator, DB, APIs   |
| Knowledge      | Static, cut-off             | Real-time via tools            |
| Memory         | Only context window         | Short + long-term memory       |
| Planning/refl. | Implicit                    | Explicit planning, reflection  |
| Autonomy       | Passive, user-driven        | Autonomous loop until goal met |
| Risk           | Wrong text                  | Wrong ACTIONS (higher stakes)  |
+----------------+-----------------------------+--------------------------------+
Example: "Book cheapest flight Delhi-Mumbai tomorrow": LLM gives tips; agent
searches flight API, compares, books, emails ticket.

--------------------------------------------------------------------------------
A4.3 [MEDIUM] Agentic AI and progression (S5)
--------------------------------------------------------------------------------
Agentic AI = system of MULTIPLE specialised agents coordinated by an
ORCHESTRATOR, sharing memory, with human-in-the-loop, solving complex goals.
Progression: LLM workflow (fixed prompts) -> RAG (adds retrieval) -> AI agent
(LLM decides tools/steps) -> Agentic AI (multi-agent + orchestration + HITL).

--------------------------------------------------------------------------------
A4.4 [HIGH] Agent architecture and 5-step loop                     DIAGRAM D13
--------------------------------------------------------------------------------
Five steps (S5): 1 Get the mission (goal) 2 Scan the scene (gather context,
data) 3 Think it through (plan) 4 Take action (tools) 5 Learn & adapt
(evaluate). Example: schedule a meeting - read request, check calendars,
plan slot, send invite, confirm/retry.
D13  SINGLE-AGENT ARCHITECTURE
                 +------------------- USER GOAL ------------------+
                 v                                                |
        +------------------+     +----------------------------+   |
        | PERCEPTION       |---->| LLM BRAIN                  |   |
        | (input, context) |     | Planning / Reasoning /     |   |
        +------------------+     | Reflection                 |   |
                                 +------+--------------+------+   |
                                        |              ^          |
                             +----------v---+   +------+-------+  |
                             | ACTION /TOOLS|   | MEMORY       |  |
                             | search, calc,|   | short-term   |  |
                             | DB, code, API|   | long-term(VDB|  |
                             +------+-------+   +--------------+  |
                                    v                             |
                              ENVIRONMENT -> observation ---------+
                                                          final answer

--------------------------------------------------------------------------------
A4.5 [HIGH] Planner, Executor, Memory, Feedback loop (4 marks)      DIAGRAM D14
--------------------------------------------------------------------------------
PLANNER: interprets goal, decomposes into ordered sub-tasks, picks tools.
  (GNN example plan: search papers -> select top 3 -> retrieve abstracts ->
  summarise.)
EXECUTOR: carries out each step by calling tools (search, calculator, DB,
  code interpreter, APIs) and returns observations.
MEMORY: short-term = current task/thread context (steps done, results);
  long-term = persistent knowledge, user preferences, past episodes (vector
  DB). Prevents repeating work, enables personalisation.
FEEDBACK LOOP: evaluates each result - did the tool succeed? Is the result
  correct/relevant/complete? If not: refine query, change source/tool,
  re-plan, retry (bounded); if yes: continue/answer.
D14  PLANNER-EXECUTOR-MEMORY-FEEDBACK
    Goal --> [PLANNER] --plan--> [EXECUTOR] --tool call--> [TOOLS/ENV]
                ^                     ^                         |
                |                     |                      result
                |              +------+------+                  v
                |              |   MEMORY    |<-------- [FEEDBACK/EVALUATE]
                |              | short/long  |              |        |
                |              +-------------+            good     poor
                |                                          |        |
                +-------------- updated plan --------------+--------+
                                                           v
                                                     Final answer
Note (S5): the plan-action interface is framework-specific (LangGraph and
CrewAI plans are not interoperable).

--------------------------------------------------------------------------------
A4.6 [MEDIUM] Agent types (S5)                                 TABLES T22, T23
--------------------------------------------------------------------------------
T22  REACTIVE vs DELIBERATIVE
+--------------+------------------------------+--------------------------------+
| Aspect       | Reactive                     | Deliberative                   |
+--------------+------------------------------+--------------------------------+
| Decision     | Condition -> action rules,   | Builds internal world model,   |
|              | no internal model            | plans ahead                    |
| Memory       | None/minimal                 | Yes                            |
| Speed        | Very fast                    | Slower                         |
| Adaptability | Low, simple env.             | High, complex goals            |
| Example      | Roomba vacuum                | Waymo self-driving car         |
+--------------+------------------------------+--------------------------------+
T23  TOOL-USING vs PLANNING AGENTS
+--------------+------------------------------+--------------------------------+
| Aspect       | Tool-using                   | Planning                       |
+--------------+------------------------------+--------------------------------+
| Core ability | Pick & call right tool for   | Decompose long goals into      |
|              | a request                    | multi-step plans, re-plan      |
| Horizon      | Short (1-3 steps)            | Long                           |
| Example      | LangChain assistants, GitHub | Auto-GPT, research assistants  |
|              | Copilot                      |                                |
| Risk         | Wrong tool/params            | Loops, drift, cost             |
+--------------+------------------------------+--------------------------------+
Also: single-agent vs multi-agent; learning agents.

--------------------------------------------------------------------------------
A4.7 [HIGH] Tools, Toolkits, Chains, Callbacks (S5, NB)              TABLE T24
--------------------------------------------------------------------------------
Tool: a single function the agent can call, with name + description + input
schema (e.g., weather API, DuckDuckGo search - NB toolkit demo).
Toolkit: group of related tools for one system (SQL toolkit: query, list
tables, describe schema).
Chain: fixed sequence of components where output of one is input of the next
(query -> prompt template -> LLM -> output parser). NB: search_step |
summarize_step; cleaner | formatter | llm | StrOutputParser (callables).
Callbacks: hooks fired on events (start/end of LLM/tool) for logging,
debugging, monitoring, token/cost tracking (LangSmith tracing in NBs).
Tool types: data (retrieve), action (do), orchestration (call other agents).
T24
+------------+--------------------------+----------------------+-----------------+
| Concept    | What                     | Control flow         | Example         |
+------------+--------------------------+----------------------+-----------------+
| Tool       | One callable capability  | Chosen by agent      | Weather API     |
| Toolkit    | Bundle of related tools  | Agent picks inside   | SQL toolkit     |
| Chain      | Fixed pipeline of steps  | Developer-defined,   | Prompt->LLM->   |
|            |                          | deterministic order  | parser          |
| Callback   | Event hook (observability| Runs alongside, no   | Logging, cost   |
|            |                          | decisions            | tracking        |
+------------+--------------------------+----------------------+-----------------+
Order-refund example (S5): get_order -> track_shipping -> if not shipped ->
issue_refund (agent chains tools conditionally).

--------------------------------------------------------------------------------
A4.8 [HIGH] Zero-shot agent, ReAct, Plan-and-Execute            D15, TABLE T25
--------------------------------------------------------------------------------
Zero-shot agent: chooses a tool from tool descriptions only, no examples
(e.g., "45 x 12" -> calculator -> 540).
ReAct (Yao et al., 2022): interleaves Thought (reasoning) -> Action (tool
call) -> Observation (tool result), repeating until Final Answer.
Plan-and-Execute: planner LLM writes the full plan first; executor performs
each step; re-plan if needed (e.g., "list top AI companies and their
revenues").
D15  ReAct LOOP
   Question
     v
  +--------+     +--------+     +-------------+
  |Thought |---->| Action |---->| Observation |---+
  +--------+     +--------+     +-------------+   |
     ^                                             |
     +------------- (not done) --------------------+
     | (done)
     v
  Final Answer
T25
+--------------+--------------------+--------------------+----------------------+
| Aspect       | Zero-shot agent    | ReAct              | Plan-and-Execute     |
+--------------+--------------------+--------------------+----------------------+
| Planning     | None, 1 step       | Step-by-step,      | Whole plan upfront   |
|              |                    | interleaved        |                      |
| Adaptivity   | Low                | High (each obs.)   | Medium (re-plan)     |
| LLM calls    | Few                | One per step       | Planner + executor   |
| Transparency | Low                | High (trace)       | High (explicit plan) |
| Best for     | Simple single tool | Dynamic info tasks | Long, structured     |
|              | (calculator)       | (search + calc)    | tasks (reports)      |
| Weakness     | Fails multi-step   | Loops, many tokens | Rigid if world shifts|
+--------------+--------------------+--------------------+----------------------+

--------------------------------------------------------------------------------
A4.9 [MEDIUM] Planner-Executor-Critic (NB)                         DIAGRAM D16
--------------------------------------------------------------------------------
Three LLM roles: PLANNER breaks topic into steps; EXECUTOR produces content
for steps; CRITIC reviews output (strength + improvement) and can trigger
revision. NB used LaMini-Flan-T5-783M with three prompt chains on "Type 1 vs
Type 2 error"; executor output was weak/inaccurate - exactly why a critic is
needed.
D16  PLANNER-EXECUTOR-CRITIC
  Task -> [PLANNER] -> steps -> [EXECUTOR] -> draft -> [CRITIC]
                ^                    ^                   |
                |                    +-- revise (minor) -+
                +------- re-plan (major issue) ----------+
                                                         | approved
                                                         v
                                                   Final output
Benefit: self-correction, quality; cost: extra LLM calls, latency; critic can
also be wrong.

--------------------------------------------------------------------------------
A4.10 [MEDIUM] Memory, reflection, action selection (S5)
--------------------------------------------------------------------------------
Memory: short-term (conversation thread/scratchpad), long-term (vector DB of
facts/episodes, user profile). Layered: working -> episodic -> semantic.
Reflection: self-reflection prompts ("Is this correct? what is missing?"),
CoT reasoning before acting.
Action selection: rule-based (if-else), LLM-based (model picks tool from
descriptions), planning-based (search over plans). Tool shortlisting:
similarity search between query and tool descriptions when many tools exist.
Structured reasoning, checkpoints ("Check Relevance" -> if fail "Rewrite
Input"), resource integration (APIs, DBs).

--------------------------------------------------------------------------------
A4.11 [MEDIUM] Agent frameworks (S5)                                  TABLE T26
--------------------------------------------------------------------------------
T26
+-------------+---------------------+------------------+---------------------+-------------------+
| Aspect      | LangChain           | LangGraph        | AutoGen (Microsoft) | CrewAI            |
+-------------+---------------------+------------------+---------------------+-------------------+
| Paradigm    | Chains + agents,    | Stateful graph   | Multi-agent         | Role-based crews  |
|             | tools, memory       | (nodes/edges,    | conversations       | (role, goal,      |
|             |                     | cycles)          |                     | backstory, tasks) |
| Multi-agent | Basic               | Yes, explicit    | Core feature        | Core feature      |
| Control     | Linear/simple loops | Fine-grained,    | Emergent via chat   | Process: sequential|
|             |                     | checkpoints, HITL|                     | /hierarchical     |
| Best for    | RAG apps, simple    | Complex, reliable| Research, code-     | Business workflows|
|             | tool agents         | production flows | writing agent teams | with clear roles  |
+-------------+---------------------+------------------+---------------------+-------------------+

--------------------------------------------------------------------------------
A4.12 [HIGH] Guardrails and limitations (S5)
--------------------------------------------------------------------------------
Guardrails: (1) content filtering (input/output moderation, PII redaction,
prompt-injection detection); (2) restricted tool access (least privilege,
allow-lists, read-only default, rate/amount limits); (3) output validation
(schema checks, fact check vs DB, policy rules); (4) human-in-the-loop for
high-impact actions. Goals: prevent harmful outputs, unauthorised actions,
data leakage. Plus: audit logs/callbacks, max-iteration limits, sandboxing.
Limitations: latency (many LLM calls), hallucination (wrong tool/params,
fabricated observations), prompt fragility, infinite loops, cost, security
(prompt injection via tool results), evaluation difficulty.

--------------------------------------------------------------------------------
MODULE 4 SCENARIO VARIATIONS
--------------------------------------------------------------------------------
A4.S1 [HIGH] Top-3 GNN papers -> Part 8, M-Q4(b).
A4.S2 [HIGH] ReAct Japan population -> Part 8, M-Q4(c)(i).
A4.S3 [HIGH] Linear workflow with irrelevant result -> Part 8, M-Q4(c)(ii).
A4.S4 [HIGH] Customer-support agent risks/guardrails -> Part 8, M-Q4(d).
A4.S5 [MEDIUM] "Agent keeps calling search in a loop." Add max iterations,
  memory of tried queries, critic that stops when no progress, fallback.
A4.S6 [MEDIUM] "Travel agent must plan multi-city trip with budget." Plan-and-
  Execute (or LangGraph): planner -> flight/hotel tools -> budget calculator ->
  critic checks constraints -> HITL before booking (write action).

################################################################################
PART 7 - RESPONSIBLE AI (S6)
################################################################################

--------------------------------------------------------------------------------
A5.1 [HIGH] Responsible AI: definition, principles, socio-technical view
--------------------------------------------------------------------------------
Definition: Responsible AI = designing, building and deploying AI that is
people-centred, aligned with human values and law, and accountable for its
impacts across the lifecycle.
Five principles (S6):
 1 Fairness - no unjust discrimination across groups.
 2 Accountability - clear ownership, audit, redress.
 3 Transparency/explainability - documentation, model cards, explanations.
 4 Privacy - data protection, consent, minimisation.
 5 Safety/reliability - robust, secure, no harm.
Socio-technical: fairness is not purely a technical metric; it involves
social context, stakeholders, power, law. Technical concerns (metrics,
algorithms) + social concerns (who is harmed, values, participation).
Practitioner findings (Madaio et al., 2020): consider fairness EARLY, involve
stakeholders, do disaggregated evaluation, document with model cards and
datasheets.

--------------------------------------------------------------------------------
A5.2 [HIGH] Case studies (S6)
--------------------------------------------------------------------------------
- Gender Shades (Buolamwini & Gebru, 2018): commercial face-gender
  classifiers had error up to ~34% for darker-skinned women vs <1% for
  lighter-skinned men -> representation bias in training data.
- COMPAS recidivism (ProPublica, 2016): Black defendants who did not reoffend
  were labelled high-risk 44.9% vs 23.5% for white -> unequal FPR. Northpointe
  replied the tool satisfied predictive parity -> shows metric conflict.
- Amazon hiring tool: trained on 10 years of male-dominated resumes,
  penalised "women's" -> historical bias; scrapped.
- Healthcare algorithm (Obermeyer 2019): used COST as proxy for health need;
  less was spent on Black patients -> under-referred -> measurement/proxy
  bias.
- Credit scoring, predictive policing: feedback loops amplify bias.

--------------------------------------------------------------------------------
A5.3 [HIGH] Types and sources of bias (S6)
--------------------------------------------------------------------------------
Types: statistical/historical bias (data reflects past inequality);
representation bias (groups under-sampled); measurement bias (bad proxies,
e.g. cost for need, arrests for crime); automation bias (humans over-trust AI).
Sources across lifecycle: data collection -> labelling (annotator bias) ->
model development (objective, features, proxies) -> deployment (context
shift, feedback loops).

--------------------------------------------------------------------------------
A5.4 [HIGH] Fairness metrics (S6)
--------------------------------------------------------------------------------
A = protected attribute (0 unprivileged, 1 privileged), Y true, Y^ predicted.
 Demographic (statistical) parity: P(Y^=1|A=0) = P(Y^=1|A=1)
    equal selection rates regardless of true label.
 Equal opportunity: P(Y^=1|Y=1,A=0) = P(Y^=1|Y=1,A=1)   (equal TPR)
 Equalized odds: equal TPR AND equal FPR across groups.
 Predictive parity: P(Y=1|Y^=1,A=0) = P(Y=1|Y^=1,A=1)   (equal precision/PPV)
 Calibration [slides mention within predictive parity/calibration testing]:
    for every score s, P(Y=1|S=s,A=a) = s for all groups.
 Disparate impact ratio = P(Y^=1|A=0) / P(Y^=1|A=1); < 0.8 flags bias
    (four-fifths rule, US EEOC).
Example: loans approved 30% women, 50% men -> DI = 0.6 < 0.8 -> flag.

--------------------------------------------------------------------------------
A5.5 [HIGH] Impossibility theorem; choosing a metric
--------------------------------------------------------------------------------
Chouldechova (2017) / Kleinberg et al.: when base rates differ between groups,
a classifier cannot simultaneously satisfy predictive parity (calibration)
and equal FPR/FNR (equalized odds) - unless prediction is perfect. COMPAS
dispute is exactly this. Therefore choosing a fairness metric is a VALUE
JUDGEMENT driven by context: hiring/selection -> demographic parity or equal
opportunity; criminal justice -> equal FPR (avoid wrongly flagging); medical
risk scores -> calibration.

--------------------------------------------------------------------------------
A5.6 [MEDIUM] Bias detection methods (S6)
--------------------------------------------------------------------------------
Disaggregated evaluation (accuracy/TPR/FPR per group and intersections);
disparate impact ratio (<0.8); calibration testing per group; counterfactual
fairness (flip gender/race in input -> does output change? - very useful for
LLMs: swap names in resumes).

--------------------------------------------------------------------------------
A5.7 [HIGH] Bias mitigation: pre / in / post-processing               TABLE T27
--------------------------------------------------------------------------------
Pre-processing (fix the data): reweighing (weights to balance group x label),
resampling (oversample minority, SMOTE), data augmentation, remove/transform
proxy features.
In-processing (fix the learning): adversarial debiasing (adversary tries to
predict A from model output; model penalised), fairness constraints in the
objective (Zafar et al.; Fairlearn ExponentiatedGradient, GridSearch),
MetaFairClassifier.
Post-processing (fix the outputs): group-specific thresholds (e.g. 0.4 for
unprivileged, 0.6 privileged), reject-option classification (in uncertain
band 0.4-0.6 assign favourable outcome to unprivileged), calibrated
equalized odds (Hardt et al., 2016).
T27
+--------------+------------------------+------------------------+-------------------------+
| Aspect       | Pre-processing         | In-processing          | Post-processing         |
+--------------+------------------------+------------------------+-------------------------+
| Stage        | Before training (data) | During training        | After prediction        |
| Techniques   | Reweighing, SMOTE,     | Adversarial debiasing, | Threshold optimizer,    |
|              | augmentation           | fairness constraints   | reject option, calib.   |
|              |                        | (ExponentiatedGradient)| equalized odds          |
| Model access | Not needed             | Full (retrain)         | Only scores (black box) |
| Pros         | Model-agnostic, fixes  | Strongest trade-off    | Easy, no retraining,    |
|              | root cause             | control                | works for vendor model  |
| Cons         | May distort data,      | Complex, needs retrain,| Needs A at inference,   |
|              | indirect effect        | slower                 | legal concerns, may     |
|              |                        |                        | lower accuracy          |
+--------------+------------------------+------------------------+-------------------------+

--------------------------------------------------------------------------------
A5.8 [MEDIUM] AIF360 and Fairlearn (S6)
--------------------------------------------------------------------------------
AIF360 (IBM): 70+ fairness metrics, 10+ mitigation algorithms (pre/in/post),
datasets COMPAS, Adult, German credit.
Fairlearn (Microsoft): MetricFrame (disaggregated metrics), mitigations
ExponentiatedGradient, GridSearch (in-processing), ThresholdOptimizer
(post-processing), dashboard/visualisation.
Lab demo: load data -> train baseline -> compute group metrics -> mitigate ->
compare fairness vs accuracy.

--------------------------------------------------------------------------------
A5.9 [HIGH] Bias audit lifecycle                                    DIAGRAM D17
--------------------------------------------------------------------------------
D17  SIX-STEP BIAS AUDIT
 [1 Define protected groups & harms] -> [2 Split data by group]
        -> [3 Compute performance per group (acc, TPR, FPR)]
        -> [4 Compute fairness metrics (DP, EO, DI ratio)]
        -> [5 Visualise & interpret (trade-offs, stakeholders)]
        -> [6 Document (model card, datasheet), mitigate, monitor]
                 ^                                                 |
                 +---------------- re-audit after changes ---------+

--------------------------------------------------------------------------------
A5.10 [HIGH] GenAI-specific risks (S6)
--------------------------------------------------------------------------------
Why GenAI is harder: scale of use, opacity, web-scraped training data,
RLHF annotator bias, open-ended outputs (no single label to test).
Risks: stereotyped text/images; hallucination & misinformation (mitigate:
RAG grounding, calibration/uncertainty, Constitutional AI, red-teaming);
multimodal harms - non-consensual intimate imagery (NCII), deepfakes, voice
cloning (vishing), fake video; privacy leakage; copyright.

--------------------------------------------------------------------------------
A5.11 [MEDIUM] Law, design and engineering responses (S6)
--------------------------------------------------------------------------------
Law: EU AI Act - risk tiers: unacceptable (banned, e.g. social scoring), high
(hiring, credit, medical: conformity assessment, documentation, human
oversight), limited (transparency, e.g. chatbots/deepfake labels), minimal.
GDPR - data protection, "right to explanation" for automated decisions; tort
liability; antitrust.
Design: participatory design, value-sensitive design.
Engineering: differential privacy (noise bounds individual influence),
federated learning (data stays on device), explainability LIME/SHAP,
adversarial robustness/security, formal verification.

--------------------------------------------------------------------------------
A5.12 [MEDIUM] Open challenges and future trends (S6)
--------------------------------------------------------------------------------
Governance gaps and "ethics washing"; lack of evaluation standards for GenAI;
energy and water cost of training; hidden labour (annotators); consent for
training data; participation gap (affected communities not consulted).
Key takeaways: fairness is socio-technical; metrics conflict -> choose by
context; audit across lifecycle; document; combine law + design + engineering.
Future (ADDITIONAL): multimodal/agentic AI regulation, watermarking/C2PA
provenance, smaller efficient models, AI-assisted red-teaming.

--------------------------------------------------------------------------------
RESPONSIBLE AI SCENARIOS
--------------------------------------------------------------------------------
A5.S1 [HIGH] "LLM resume screener selects 45% men vs 25% women."
  Understand: hiring = high-risk (EU AI Act). Problem: DI = 25/45 = 0.56 <
  0.8. Concept: audit + mitigation. Solution: counterfactual test (swap
  names/gender words), remove proxies, reweigh data / fairness constraint
  (equal opportunity), threshold optimizer, HITL review, model card.
  Trade-off: some accuracy loss; legal limits on using A at inference.
A5.S2 [MEDIUM] "Loan model: group FPR differs; vendor black box." Post-
  processing (ThresholdOptimizer / calibrated equalized odds) since no
  retraining access; monitor; explain via SHAP.
A5.S3 [MEDIUM] "Deepfake voice scam of a CEO." Risks: vishing; controls:
  verification protocols, watermarking/provenance, detection models,
  awareness, regulation (transparency obligations).
A5.S4 [MEDIUM] "Medical GenAI gives confident wrong advice." Hallucination:
  RAG on vetted sources with citations, refusal when unsure, calibration,
  clinician in the loop, red-teaming, disaggregated eval across patient
  groups.

################################################################################
PART 8 - MODEL QUESTION PAPER: COMPLETE SOLUTIONS (with exact marks)
################################################################################
(Classmate's solution validated; CORRECTION/NOTE lines mark improvements.)

=============================== M-Q1 (25) =====================================
M-Q1 a(i) Discriminative vs Generative; why generative for text? [3]
 -> Write A1.2: definitions with P(Y|X) vs P(X)/P(X,Y), 4-row table T1,
 examples (logistic regression/BERT classifier vs GPT/LLaMA/Stable Diffusion),
 then: generative LLM models P(next token | previous tokens), so it can sample
 new fluent sequences.  [1 mark diff + 1 examples + 1 suitability]
 NOTE: solved paper correct.

M-Q1 a(ii) Role of Transformer and self-attention in GPT-4/LLaMA [4]
 -> A1.8: components list, short D1/D2 diagram, attention formula
 softmax(QK^T/sqrt(dk))V, 4 reasons (long-range, parallel, context,
 multi-head) + "it/robot" example. NOTE: correct; add the formula and the
 causal mask (decoder-only) for full marks.

M-Q1 b Models for (i) Text-to-Text (ii) Image-to-Vector (iii) Audio-to-Text [6]
 -> A1.12 (2 marks each: definition + 2 models + example).
 (i) T5/FLAN-T5, BART, GPT/LLaMA; (ii) CLIP image encoder, ViT, ResNet;
 (iii) Whisper, Wav2Vec 2.0. Add summary table. NOTE: correct.

M-Q1 c Customer-support chatbot with vague prompts [6]
 1 Understand: generic prompt "Help the customer" -> irrelevant answers.
 2 Problem: no role, scope, format, fallback.
 (i) Zero-shot with clarity [3]:
   SYSTEM: "You are a polite customer-support assistant for ShopX, an online
   store. Answer only questions about orders, delivery, returns and refunds.
   Reply in at most 3 sentences, friendly tone. Always ask for the order ID
   if needed. If the question is outside scope or you are unsure, say you
   will connect them to a human agent. Never invent order details."
   USER: "Where is my parcel?" -> "I'm sorry for the wait! Could you share your
   order ID so I can check the delivery status?"
   Why better: role + scope + format + fallback (S1 guidelines); temperature
   ~0.2 for consistency.
 (ii) Few-shot with 3 examples [3]:
   "Customer: Where is my order? -> Assistant: Please share your order ID and
    I will track it for you.
    Customer: I want to return shoes. -> Assistant: You can return within 30
    days via Orders > Return. Do you need the return label emailed?
    Customer: Item arrived damaged. -> Assistant: Sorry about that! Please
    send a photo and order ID; we will replace or refund it.
    Customer: My refund hasn't come. -> Assistant:"
   Trade-off observed: few-shot gives consistent tone/format and handles
   intents better, BUT costs more tokens (cost, latency, less context room),
   model may copy examples too literally/over-fit to them, examples must be
   maintained; zero-shot is cheaper but less consistent. (Table T6.)

M-Q1 d API vs self-hosted: latency, scalability, updates [6]
 (i) Real-time chatbot [3]: needs low, predictable latency, bursty traffic.
   API: latency = network + provider queue (typ. 0.5-3 s, rate limits),
   elastic scaling handled by provider (good for bursts), updates automatic
   but may change behaviour -> pin model version, regression tests.
   Self-hosted: low network latency and controllable (vLLM batching,
   quantized 7-13B model), but must provision GPUs for PEAK load and
   autoscale; you control updates (stable, but manual patching).
   Recommendation: API (or managed endpoint) for fast launch and elastic
   bursts, with version pinning and streaming responses; self-host if data
   privacy rules or very high steady volume.
 (ii) Batch summarisation [3]: latency per request not critical, throughput
   and cost per document matter.
   API: batch APIs/parallel calls, but rate limits/quotas and per-token cost
   grow with millions of docs; sensitive documents leave the org; provider
   updates could change summaries mid-project.
   Self-hosted: can run overnight at full GPU utilisation with large batches
   (high throughput, fixed cost), data stays internal, model version frozen
   -> reproducible summaries.
   Recommendation: self-hosted open model (e.g. LLaMA/Mistral, possibly LoRA-
   tuned for summary style) for large recurring confidential batches; API
   for small/one-off batches.
 CORRECTION: the solved paper lists pros/cons but does not commit to a choice;
 examiners expect a justified recommendation for each case.

=============================== M-Q2 (25) =====================================
M-Q2 a(i) PEFT vs full FT; why critical for LLaMA [3] -> A2.3 + T9 +
 memory numbers (12 bytes/param; 13B ~156 GB full FT vs single GPU with
 QLoRA). NOTE: correct; add numbers for full marks.
M-Q2 a(ii) LoRA principle; why small matrices [2] -> A2.5: W = W0 + BA,
 r << min(d,k), frozen W0, low intrinsic rank; fewer params/memory, no
 forgetting, mergeable. Example 4096x4096 r=8: 16.7M -> 65K params.
 NOTE: classmate's 1000x1000 r=8 example fine (1M -> 16K).
M-Q2 b(i) QLoRA vs LoRA [3] -> A2.7 definition + T11 (4 rows).
M-Q2 b(ii) When QLoRA; quantization techniques [4] -> scenarios: VRAM
 limited (<=24 GB) with 7B-70B, consumer/Colab GPUs, low budget, many
 experiments; techniques: NF4 4-bit, paged optimizers (both in slides),
 double quantization (ADDITIONAL - QLoRA paper), BF16 compute dtype.
 CORRECTION: solved paper lists double quantization as if from lecture; it is
 correct literature but mark it as from the QLoRA paper.

M-Q2 c 13B LLaMA, LoRA, 16 GB VRAM, faster convergence; lr 1e-4, r 16,
 alpha 32, epochs 3. Three adjustments with new values [7]
 1 Understand: 13B in FP16 = ~26 GB weights alone -> does NOT fit 16 GB even
   before adapters/activations. Need memory reduction AND fast convergence.
 Adjustment 1 - Load base in 4-bit (switch LoRA -> QLoRA: NF4 + paged AdamW,
   BF16 compute) [memory]. 13B x 0.5 byte ~ 6.5-7.5 GB -> fits with room
   for adapters and activations. This is the essential change.
 Adjustment 2 - Rank 16 -> 8, alpha 32 -> 16 (keep alpha/r = 2) [memory &
   speed]. Halves adapter params/optimizer states; fewer params converge
   faster on instruction data; keeping ratio keeps update scale.
 Adjustment 3 - Learning rate 1e-4 -> 2e-4 with short warmup (~3%) + cosine
   decay [convergence]. LoRA/QLoRA tolerate higher LR; reaches low loss in
   fewer steps; warmup prevents early instability; watch for loss spikes.
 Adjustment 4 (optional/alt.) - Epochs 3 -> 1-2 with early stopping
   [convergence/time]: instruction tuning usually converges in 1-2 epochs;
   3 risks overfitting; saves 33-66% time.
 Supporting: per-device batch 1-2 + gradient accumulation 8-16 (effective
   batch 16), gradient checkpointing, max_seq_len 512-1024.
 Summary table: Param | Old | New | Addresses
   base precision | 16-bit | 4-bit NF4 | memory
   r / alpha     | 16/32  | 8/16      | memory+speed
   learning rate | 1e-4   | 2e-4+warmup| convergence
   epochs        | 3      | 1-2       | time/overfit
 Trade-offs: 4-bit tiny accuracy loss and dequant overhead; lower rank less
 capacity; higher LR risk of divergence -> monitor validation loss.
 CORRECTION: solved paper keeps QLoRA only as a footnote and leaves epochs
 unchanged; but with 16 GB, 4-bit loading is mandatory for 13B, and the
 epochs value was explicitly given, so adjusting it earns marks.

M-Q2 d SFT -> RM -> PPO; why multi-stage; role of human preferences [6]
 -> A2.12 with D6, then each stage (data, loss, output), PPO objective
 r - beta*KL, then "why multi-stage" (pre-training != intent; SFT limited
 coverage; comparing is easier than writing; RM generalises; PPO optimises
 on unlimited prompts; KL keeps fluency), ChatGPT (RLHF+PPO), Claude
 (Constitutional AI + preference training), human preferences = the
 definition of "good" (HHH) -> encoded in RM. NOTE: solved paper correct.

=============================== M-Q3 (25) =====================================
M-Q3 a(i) Embeddings [3] -> A3.4 (definition, generation steps, headache
 example). NOTE: correct.
M-Q3 a(ii) Semantic vs keyword in RAG [4] -> A3.5 + T15 + example
 ("heart attack" vs "myocardial infarction") + note hybrid best practice.
 NOTE: solved paper correct; ADD the limitation (exact codes) to show balance.
M-Q3 b HNSW vs exhaustive [6] -> A3.10 with D10, build+search steps,
 parameters M/ef, T17 comparison, pros/cons. NOTE: correct.
M-Q3 c Medical RAG "contraindications for Aspirin"
 (i) steps [4] -> D8 specialised: offline: collect trusted sources
  (monographs, guidelines) -> chunk by section with title "Aspirin -
  Contraindications" + overlap + metadata (drug, section, date) -> domain
  embedding (e.g. biomedical) -> HNSW vector DB. Online: embed query ->
  hybrid search + metadata filter drug=Aspirin -> top-k -> cross-encoder
  rerank -> prompt "answer only from sources, cite, say not found" -> LLM
  (low temperature) -> answer listing contraindications with citations and a
  "consult a doctor" disclaimer.
  (Contraindication examples - only if asked: hypersensitivity to NSAIDs,
  active GI bleeding/peptic ulcer, bleeding disorders, children/teenagers with
  viral illness (Reye's syndrome) - but the RAG answer must come from the
  retrieved source.)
 (ii) one failure + fix [3]: Failure: retrieved chunks talk about aspirin
  dosage/indications or ibuprofen contraindications (semantic drift; title-
  less chunks; exact drug name weak in dense search) -> LLM answers
  incompletely/hallucinates. Fix: hybrid BM25+dense with metadata filter on
  drug name + cross-encoder re-ranking + title-prefixed chunks + similarity
  threshold (refuse if below). NOTE: solved paper correct, rich.
M-Q3 d Chunking; one vs multiple vectors [5] -> A3.7 + D9 + T16 + NB evidence
 (overlap+title chunks answered "John McCarthy" correctly).

=============================== M-Q4 (25) =====================================
M-Q4 a(i) Agent vs LLM [3] -> A4.1 definition + T21 (4 rows) + flight example.
M-Q4 a(ii) Planner, Executor, Memory, Feedback [4] -> A4.5, 1 mark each + D14.
M-Q4 b Top-3 GNN papers + summaries [6]
 Planner: goal -> plan: (1) search scholarly source (arXiv/Semantic Scholar)
 "graph neural networks" sorted by citations/relevance; (2) rank & select top
 3 (criteria: citations, venue, relevance - e.g. foundational GCN, GraphSAGE,
 GAT-type papers as candidates); (3) retrieve abstracts/key sections;
 (4) summarise each (problem, method, result); (5) compile answer.
 Executor: calls search tool -> observations (list) -> retrieval tool ->
 abstracts -> LLM summarisation; stores results in short-term memory.
 Sequence: Plan -> Search -> Select -> Retrieve -> Evaluate -> Summarise ->
 Answer (draw D14 variant).
 Feedback when poor (blogs, off-topic, missing abstracts): detect via
 relevance check/critic; refine query ("graph neural network" survey, GCN,
 GAT; add year/citation filters); switch source; re-plan; bounded retries;
 if still poor, report limitation to user. NOTE: solved paper correct.
M-Q4 c(i) ReAct trace: Japan population and 10% [4]
 Thought 1: I need Japan's CURRENT population; my training data may be old ->
   use search.
 Action 1: Search["current population of Japan"]
 Observation 1: "Japan's population is about <P> (approx. 123-124 million,
   latest official estimate)."   (value = whatever the tool returns)
 Thought 2: Now compute 10% of P accurately -> calculator.
 Action 2: Calculator[P x 0.10]
 Observation 2: e.g. if P = 123,800,000 -> 12,380,000.
 Thought 3: I have both values with source; answer.
 Final Answer: Japan's population is about P (source, date); 10% is P/10
   (~12.4 million).
 CORRECTION/NOTE: solved paper states 123,000,000 as a fact; in an exam write
 it as "observation returned by the tool (approx.)" - the point of ReAct is
 that the figure comes from the tool, not memory.
M-Q4 c(ii) Missing step in "Query -> Agent -> Search -> Result -> Final" [3]
 Missing: EVALUATION / FEEDBACK (reflection, relevance check) step between
 Result and Final Answer, with a loop back to re-plan/rewrite query.
 Handling: check relevance vs intent -> if irrelevant discard -> rewrite
 query / switch tool -> retry (max N) -> if still nothing, tell user or ask
 clarifying question; never answer from irrelevant result.
 Corrected: Query -> Agent -> Search -> Result -> [Check relevance] -pass->
 Final Answer; -fail-> Rewrite query -> Search ...  NOTE: correct.
M-Q4 d Customer-support agent with DB, email, API
 (i) two risks [2]: (1) unauthorised/destructive actions - wrong refunds,
  deleting/updating records, mass emails (hallucination or prompt
  injection); (2) data leakage/privacy breach - sending another customer's PII
  by email or to external API; harmful/incorrect messages.
 (ii) guardrails [3]: Risk 1 -> restricted tool access (least privilege,
  read-only by default, allow-listed operations, refund caps) + human-in-the-
  loop approval for write actions + audit logs. Risk 2 -> output validation &
  PII/content filters before email/API, data access scoped to authenticated
  customer, prompt-injection filtering. NOTE: solved paper correct.

################################################################################
PART 9 - INTEGRATED 25-MARK QUESTIONS AND CROSS-MODULE SCENARIOS
################################################################################
Structure for each: (1) understand (2) problem (3) concepts from modules
(4) architecture diagram (5) design steps (6) justification (7) evaluation
(8) risks + guardrails + Responsible AI (9) trade-offs (10) conclusion.

I-1 [HIGH] "Design an enterprise HR policy assistant for 50,000 employees."
 M1: choose model - self-hosted LLaMA/Mistral (privacy) or API; system prompt
 with role, scope, refusal. M3: RAG over handbook (chunk 300-500 tokens,
 overlap, title prefix, metadata by country/version), HNSW, hybrid search,
 rerank, citations. M2: LoRA-tune for company tone if needed (not for facts).
 M4: agent tools - leave balance API (read), ticket creation (write -> HITL).
 Eval: Recall@k, faithfulness/RAGAS, human sample. RAI: privacy (access
 control per employee), fairness of answers across locations, logging.
 Diagram: User -> Guardrail -> Agent(router) -> {RAG retriever | HR API} ->
 LLM -> output validator -> User.
I-2 [HIGH] "Medical QA assistant for doctors." RAG on vetted sources with
 citations, domain embeddings, threshold refusal, PEFT on clinical style,
 RLHF/DPO with clinician preferences, critic agent verifying claims, HITL,
 EU AI Act high-risk obligations, disaggregated evaluation across patient
 groups, hallucination mitigation.
I-3 [HIGH] "Build a research assistant agent that writes literature reviews."
 Plan-and-Execute/ReAct, search tools, RAG over retrieved PDFs (chunking),
 planner-executor-critic, memory, citation validation, cost/latency limits,
 copyright and misinformation risks.
I-4 [MEDIUM] "Startup must build a domain chatbot on one 24 GB GPU."
 QLoRA on 7-13B (NF4, r=8-16, lr 2e-4), DPO for preference alignment (cheaper
 than PPO), RAG for knowledge, quantized serving (4-bit, vLLM/llama.cpp),
 evaluation (MMLU subset not enough -> task test set + LLM-judge).
I-5 [MEDIUM] "Multimodal e-commerce shopping assistant." CLIP embeddings,
 multimodal RAG (D11), agent tools (inventory, cart - write action with
 confirmation), personalisation memory, fairness of recommendations,
 deepfake/try-on consent issues.
I-6 [MEDIUM] "Banking customer-support agent with refunds." Prompt design,
 RAG on policies, ReAct with tools (get_order, track, refund), guardrails
 (limits, HITL, PII filter), RLHF/DPO for politeness, audit logs, fairness
 (no discrimination in refund approvals - monitor DI ratio).
I-7 [MEDIUM] "AI hiring pipeline with LLM screening." Responsible-AI centred:
 bias audit (D17), counterfactual tests, mitigation T27, documentation,
 human final decision, EU AI Act high-risk, explainability.
I-8 [MEDIUM] "Compare ways to adapt an LLM to legal domain: prompting, RAG,
 PEFT, RLHF." Table: cost, data need, freshness, hallucination, control ->
 recommend RAG + LoRA + light DPO, with guardrails.
Generic 25-mark mark plan: intro/definitions 3, architecture diagram 5,
design steps 7, justification/trade-off table 5, evaluation 2, risks &
responsible AI 2, conclusion 1.

################################################################################
PART 10 - LAST-MINUTE REVISION
################################################################################

CONCEPT MAP
 GenAI -> Foundation models (LLM/LMM/reasoning) -> Transformer (self-attn)
   -> USE via Prompting (zero/few/CoT/chaining; API vs self-host)
   -> ADAPT via Fine-tuning: full | PEFT (adapter, prompt, prefix, LoRA,
      QLoRA)
   -> ALIGN via RLHF (SFT -> RM -> PPO) | DPO | GPO/GRPO | Constitutional AI
   -> GROUND via RAG (embeddings, chunking, vector DB, HNSW, rerank,
      multimodal/CLIP)
   -> ACT via Agents (planner, executor, memory, feedback; ReAct;
      tools/chains; frameworks; guardrails)
   -> GOVERN via Responsible AI (bias, fairness metrics, mitigation, audit,
      law)

ONE-LINE DEFINITIONS
 LLM - Transformer trained self-supervised to predict next token at scale.
 Self-attention - each token weighs all others: softmax(QK^T/sqrt(d))V.
 Prompt engineering - steering a frozen LLM via input design.
 Temperature - randomness of sampling; top-p - nucleus probability mass.
 PEFT - train a tiny subset/new params, base frozen.
 LoRA - DeltaW = BA, rank r << d, merged at inference.
 QLoRA - LoRA on a 4-bit NF4 frozen base + paged optimizers.
 Alignment - make model Helpful, Honest, Harmless.
 RLHF - SFT -> reward model from human rankings -> PPO with KL.
 Reward model - LLM with scalar head; chosen score > rejected.
 PPO - clipped policy-gradient RL with critic and KL to reference.
 DPO - preference loss directly on log-prob ratios, no RM/RL.
 GRPO - group sampled responses, relative advantages, no critic.
 RAG - retrieve evidence, augment prompt, generate grounded answer.
 Embedding - dense vector of meaning.
 Chunking - split docs into focused passages for embedding.
 HNSW - multi-layer proximity graph for ANN search.
 ANN - approximate nearest neighbour, trades tiny recall for speed.
 Re-ranking - cross-encoder rescoring of top candidates.
 CLIP - contrastive image-text dual encoder, shared space.
 ViT - image split into patches treated as tokens.
 Agent - LLM + tools + memory + loop pursuing a goal.
 ReAct - Thought/Action/Observation loop.
 Guardrail - control limiting agent inputs/outputs/actions.
 Demographic parity - equal positive rates; Equal opportunity - equal TPR;
 Equalized odds - equal TPR and FPR; Predictive parity - equal PPV.
 Disparate impact < 0.8 - four-fifths rule flag.

FORMULAS
 Attention = softmax(QK^T / sqrt(d_k)) V
 LM: P(x) = PROD_t P(x_t | x_<t); loss = -SUM log P(x_t|x_<t)
 Perplexity = exp(mean NLL)
 Full FT memory ~ 12 bytes/param (2 W + 2 grad + 8 Adam); 65B -> 780 GB
 QLoRA ~ 5.2 bits/param; 65B -> ~42 GB
 LoRA: h = W0x + (alpha/r)BAx; params = r(d+k)
 RM loss = -log sigma(r(x,y_c) - r(x,y_r))
 RLHF objective = r_phi(x,y) - beta KL(pi_theta || pi_SFT)
 PPO clip: min(rho A, clip(rho,1-eps,1+eps) A), rho = pi_new/pi_old
 DPO = -log sigma(beta[(log pi/pi_ref)(C) - (log pi/pi_ref)(R)])
 GRPO advantage = (r_i - mean_group)/std_group
 Cosine = A.B/(|A||B|); L2 = sqrt(SUM(a-b)^2)
 MAP = mean over queries of AP (0.8,1,0.3 -> 0.7)
 DP: P(Y^=1|A=0)=P(Y^=1|A=1); DI = P(Y^=1|A=0)/P(Y^=1|A=1)
 Effective batch = per-device batch x grad-accum steps

DIAGRAMS TO PRACTISE (location)
 D1 Transformer (A1.8)  D2 GPT decoder (A1.9)  D3 Prompt lifecycle (A1.16)
 D4 LoRA (A2.5)  D5 QLoRA (A2.7)  D6 RLHF (A2.12)  D7 DPO (A2.19)
 D8 RAG (A3.2)  D9 Chunking/vector DB (A3.7)  D10 HNSW (A3.10)
 D11 Multimodal RAG (A3.16)  D12 CLIP (A3.17)  D13 Agent arch. (A4.4)
 D14 Planner-executor-memory-feedback (A4.5)  D15 ReAct (A4.8)
 D16 Planner-executor-critic (A4.9)  D17 Bias audit (A5.9)

TABLES (location)
 T1 A1.2  T2 A1.3  T3 A1.6  T4 A1.10  T5 A1.11  T6 A1.17  T7 A1.18  T8 A1.19
 T9 A2.3  T10 A2.4  T11 A2.8  T12 A2.12  T13 A2.20  T14 A2.21  T15 A3.5
 T16 A3.7  T17 A3.9  T18 A3.11  T19 A3.16  T20 A3.17  T21 A4.2  T22/T23 A4.6
 T24 A4.7  T25 A4.8  T26 A4.11  T27 A5.7

KEYWORDS TO DROP IN ANSWERS
 self-supervised, autoregressive, causal mask, emergent abilities, context
 window, in-context learning, gold examples, version pinning, low intrinsic
 rank, NF4, paged optimizer, catastrophic forgetting, HHH, sycophancy, KL
 penalty, reward hacking, GAE, clipped objective, Constitutional AI, grounding
 , faithfulness, citation precision/recall, RAGAS, hybrid search, cross-
 encoder, ANN, ef_search, shared embedding space, contrastive learning,
 zero-shot classification, orchestrator, least privilege, human-in-the-loop,
 prompt injection, disaggregated evaluation, four-fifths rule, impossibility
 theorem, model cards, datasheets, EU AI Act risk tiers.

COMMON MISTAKES
 1 Saying LoRA reduces inference cost of the base model - it reduces
   TRAINING memory; base size unchanged (QLoRA reduces base memory).
 2 Saying QLoRA is always faster - it saves memory; per-step speed often
   slower (dequantization).
 3 Forgetting alpha/r scaling when changing rank.
 4 Claiming RAG retrains the model - it changes context only.
 5 Using different embedding models for query and documents.
 6 Calling HNSW exact - it is approximate.
 7 ReAct trace without Observation lines or with memorised facts.
 8 Agent vs LLM answer without a table.
 9 DPO "uses a reward model" - it does not (implicit reward).
 10 PPO without the KL term or the four models.
 11 Fairness: claiming all metrics can be satisfied together (impossibility).
 12 Scenario answers without concrete values / without trade-offs.
 13 Presenting additional literature (double quantization, GRPO group
    advantage) as slide content - label it.
 14 Assuming high leaderboard score = good model for your task.

NOTEBOOK FACTS TO QUOTE (concept evidence)
 SFT distilgpt2: tiny data -> learns format, not facts.
 Prompt tuning 0.0133% vs prefix tuning 0.1063% trainable params.
 Reward model pairwise loss 0.706 -> 0.581; good 0.13 > bad -0.10.
 Mock PPO: reward 1.0 -> 2.0 but repetitive text = reward hacking (no KL).
 DPO 5 pairs, 12 epochs, lr 1e-4 -> degenerate output = overfitting.
 Chunking: overlap+title found "John McCarthy"; sentence/paragraph failed.
 RAG HR bot: grounding prompt + k=3 FAISS -> correct laptop policy answer.
 CLIP fashion search: clip-vit-base-patch32 + FAISS.
 Planner-executor-critic: weak executor output justifies critic.
 Toolkit/chain demos: DuckDuckGo search tool; search | summarize chain;
 callables cleaner | formatter | LLM | parser; LangSmith tracing = callbacks.

COVERAGE AUDIT (internal check performed)
 Outline/S1: GenAI, history, LLM, Transformer, GPT, LLM list, limitations,
   prompting params/guidelines/techniques, ecosystem, evaluation, stack,
   LangChain, use cases ............................................ covered
 S2: memory math, PEFT families, LoRA, results, QLoRA, comparison,
   hyperparameters, metrics ........................................ covered
 S3: alignment, HHH, SFT, RM, PPO, hyperparams, preferences, success
   stories, challenges, DPO, GPO/GRPO .............................. covered
 S4: RAG, IR, embeddings, dense retrieval limits, chunking, kNN/ANN,
   metrics, indexes, HNSW, reranking, vector DB, evaluation, advanced RAG,
   multimodal, ViT, CLIP ........................................... covered
 S5: agents, agentic AI, loop, types, components, frameworks, tools/
   toolkits/chains/callbacks, agent kinds, memory, reflection, action
   selection, guardrails, limitations .............................. covered
 S6: principles, socio-technical, case studies, bias types/sources, metrics,
   impossibility, detection, mitigation, toolkits, audit, GenAI risks, law/
   design/engineering, challenges .................................. covered
 Model paper: all 20 sub-parts solved in Part 8 ...................... done
 27 tables, 17 diagrams ............................................. present
 Disclaimer: this bank improves preparation; it cannot guarantee marks -
 examiners reward clear, relevant, well-structured answers.

================================ END OF FILE ===================================

```