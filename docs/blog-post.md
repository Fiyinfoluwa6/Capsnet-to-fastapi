# The Tiny Version of How AI Reads Your Handwriting

*I trained a capsule network to read handwritten digits, deployed it as a drawing app, and built it all with an AI coding agent.*

I wanted to understand capsule networks properly, which meant more than reading about them. So I took an open-source implementation and got it running on current TensorFlow. Then I retrained it, wrapped it in an API, and deployed a small web app: you draw a digit with your mouse and the model guesses it.

You can try it here: **https://capsnet-api.onrender.com**
The code is here: **https://github.com/Fiyinfoluwa6/Capsnet-to-fastapi**

![The drawing app](https://raw.githubusercontent.com/Fiyinfoluwa6/Capsnet-to-fastapi/main/docs/drawing-app.png)

## What is a capsule network?

Most image models are convolutional neural networks (CNNs). A neuron in a CNN outputs a single number that says how strongly some feature, like an edge or a curve, is present. CNNs then use *pooling*, which keeps the strongest signal and throws away where it came from. That works well, but the model loses track of how the parts of an object relate to each other. A CNN can be fooled by a face with the eyes and mouth swapped, because all the right parts are there.

Capsule networks, introduced by Sara Sabour, Nicholas Frosst and Geoffrey Hinton in 2017 ([*Dynamic Routing Between Capsules*](https://arxiv.org/abs/1710.09829)), try to fix this. A **capsule** outputs a **vector** instead of a number:

- the **length** of the vector (between 0 and 1) is the probability that something is there,
- the **direction** describes *how* it looks: thickness, slant, width, position.

In place of pooling, capsules use **routing by agreement**. Low-level capsules (small strokes) each predict what the higher-level capsule (a whole digit) should look like. When many of those predictions agree, the connection gets stronger. A loop and a vertical stroke that line up the right way "vote" together for a 9. The model I used runs this routing 3 times for every image.

The network also has a **decoder**. It takes the winning digit capsule's 16 numbers and tries to redraw the original image from them. This forces those 16 numbers to actually describe the digit's appearance. You can see it in the app: the "Reconstruction" box is the model redrawing your digit from its own internal description.

My favorite visualization is below. Each row takes one of the 16 numbers in the "5" capsule and nudges it up and down. Some rows make the stroke thicker, some make it wider, some change the slant. The model learned these properties without ever being told about them.

![Tweaking each capsule dimension](https://raw.githubusercontent.com/Fiyinfoluwa6/Capsnet-to-fastapi/main/docs/manipulate-5.png)

## How I built it

I started from a fork of [Xifeng Guo's CapsNet-Keras](https://github.com/XifengGuo/CapsNet-Keras), a well-known Keras implementation of the paper. The project ended up with five pieces:

1. **Training code**, updated to run on TensorFlow 2.15.
2. **A trained model** for handwritten digits (the MNIST dataset).
3. **A FastAPI service** with a `/predict` endpoint: upload an image and get back the predicted digit, the length of every capsule, and optionally the reconstruction.
4. **A drawing page**, a single HTML file that the same server delivers.
5. **Deployment on Render's free plan**, using Docker.

### Getting old code to run

The original code was written for TensorFlow 1 in 2017 and didn't run on today's versions. Two problems needed real fixes:

- **The routing math crashed.** It used Keras functions (`map_fn` and `batch_dot`) whose behavior had changed. We rewrote it with `tf.einsum`, which does the same calculation and is easier to read.
- **The model wouldn't learn.** After the crash was fixed, training ran but accuracy stayed at about 10%, which is random guessing for 10 digits. The default way of initializing the capsule weights produced values so tiny that every capsule output was close to zero, so the model had nothing to learn from. Switching to small random values (a normal distribution with standard deviation 0.01) fixed it: accuracy hit 95% within the first 100 training batches.

The second one taught me a lot. Nothing crashed and no error appeared. The only sign was a loss value that never moved.

## Retraining the model

I trained on MNIST, which has 60,000 handwritten digit images for training and 10,000 for testing. The settings mostly followed the original repo:

- 5 epochs, batch size 100
- Adam optimizer, learning rate 0.001, multiplied by 0.9 after each epoch
- 3 routing iterations
- images randomly shifted by up to 2 pixels during training, so the model doesn't rely on exact position

There was no GPU, so it ran on an 8-core CPU at about 4.7 minutes per epoch, roughly 23 minutes in total.

Test accuracy after each epoch:

- Epoch 1: 98.65%
- Epoch 2: 98.73%
- Epoch 3: 99.16%
- Epoch 4: 99.17%
- Epoch 5: **99.22%**

That means 78 mistakes out of 10,000 test images. The most common mix-ups were 7 read as 2, and 6 read as 5, which are mistakes people make with messy handwriting too. The original author got 99.66% with 50 epochs on a GPU, and accuracy was still climbing at epoch 5, so a longer run should close most of that gap.

![Training curves](https://raw.githubusercontent.com/Fiyinfoluwa6/Capsnet-to-fastapi/main/docs/training_curves.png)

## Making it fit on a free server

My first version of the API loaded the model with full TensorFlow and used about **690 MB** of memory. Render's free plan gives you **512 MB**, so it would have crashed.

The fix was to convert the trained model to **TensorFlow Lite** and serve it with the small LiteRT runtime. TensorFlow isn't needed at all at serving time. The converted model gives the same answers: its outputs differed from the original by less than one millionth.

- **Memory:** 690 MB with full TensorFlow, 144 MB with TensorFlow Lite
- **Time per prediction:** about 55 ms with full TensorFlow, about 11 ms with TensorFlow Lite

## Making drawings look like MNIST

My first test drawings were often misread. MNIST digits are always about 20 pixels tall and centered in a 28×28 square. A drawing in the corner of the canvas looks nothing like the training data.

So before sending a drawing to the server, the page does what the MNIST creators did:
1. crop the drawing to the ink,
2. scale it so its longest side is 20 pixels,
3. move it so its center of mass is in the middle.

After that, every test digit I drew came back correct, with high confidence. The app shows the processed 28×28 image next to the result, so you can see exactly what the model sees.

## How I used Kiro

I built this with [Kiro](https://kiro.dev), an AI coding agent, working in a cloud sandbox from my browser. I described what I wanted in plain language, for example "retrain and evaluate the model", "deploy it on Render" or "make it so I can draw with my mouse". Kiro did the hands-on work and explained what it was doing along the way.

What Kiro did:
- read the repo and explained how the capsule network works, using the actual code
- set up the Python environment, found the TensorFlow 1 incompatibilities, and fixed them
- worked out why training was stuck at 10% by running short experiments, and fixed the weight initialization
- trained the model, evaluated it, and produced the confusion matrix and charts
- built and tested the FastAPI service, including a smoke test that sends 200 real digits through it
- measured memory, noticed it wouldn't fit on Render's free plan, and suggested the TensorFlow Lite conversion
- built the drawing page and tested it in a headless browser with simulated mouse strokes
- wrote the README and opened pull requests on GitHub for me to review

What I did:
- decided what to build and where to deploy it
- reviewed and merged the pull requests
- created the new GitHub repository and set up the Render service
- tested the live site myself

A few things stood out. Kiro checked its work instead of assuming it was right: after each change it ran the code, measured the result, and showed me the numbers. It was clear about what it couldn't do. When the sandbox wouldn't let it create a GitHub repo, it said so, prepared everything locally, and pushed once I'd created the repo. And when the site didn't update after I merged, it found that Render was still watching my old repository and told me which setting to change.

Using Kiro didn't mean skipping the learning. I spent less time fighting version errors and more time on what I wanted to understand: how routing works, why the initialization mattered, and why preprocessing made such a difference.

## Can this work in the real world?

**You've probably already used a much bigger version of this.** Take a photo of a handwritten note, upload it to an AI assistant like Claude or Gemini, and ask what it says. You get the text back, typed out and ready to copy, edit or search. My project does a tiny piece of that job: it reads one handwritten character at a time, and only digits.

The assistants don't use capsule networks. They use far larger vision models, built on the transformer architecture and trained on huge amounts of text and images. They read whole lines at once and use context to fill in messy letters, the way you'd guess a smudged word from the sentence around it. The core idea is the same, though: turn the pixels of handwriting into a prediction of which characters they show. Building the small version helped me understand what has to happen inside the big one. It also showed me why preprocessing matters, because a model can only read writing that looks like what it learned from.

**Digit recognition itself is a real, everyday problem.** Postal codes on envelopes, amounts on bank cheques, and handwritten numbers on forms and surveys are all versions of this task. The same setup (a trained model behind an API, plus a small front end) is how you'd put any image model into a product.

**Capsule networks are interesting wherever the arrangement of parts matters.** Researchers have tried them on medical images, such as classifying brain tumours in MRI scans, where datasets are small and the shape of a structure matters. Other targets are recognizing objects seen from new angles, and separating overlapping objects. The original paper showed that a capsule network could tell apart two digits drawn on top of each other.

**There are honest limitations too:**
- Routing is expensive. Capsule networks are slower and use more memory than CNNs of similar accuracy, which is a big reason they haven't replaced CNNs in practice.
- This model only knows the digits 0–9. It can't say "this isn't a digit", so a drawing of a cat still gets some digit. A low capsule length is a useful hint that the input is unusual.
- A production version would need authentication, rate limiting, and a paid server that doesn't sleep. On the free plan, the first request after 15 minutes of no traffic is slow.

## Try it yourself

- **Draw a digit:** https://capsnet-api.onrender.com
- **Use the API:** `curl -F "file=@digit.png" https://capsnet-api.onrender.com/predict`
- **Read the code, the training details and the full results:** https://github.com/Fiyinfoluwa6/Capsnet-to-fastapi

If you've been curious about capsule networks, retraining one is a good way to learn. The model is small enough to train on a laptop CPU in under half an hour, and the reconstruction makes it easier than usual to see what a neural network has learned.
