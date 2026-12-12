# Disaster VQA Response System

Upload a scene photo and ask a short visual question such as “What is covering the road?” FastAPI serves the dashboard and API together. Salesforce BLIP VQA Base answers from the photo. YOLOv8n independently locates common objects and draws a labeled preview.

**Research prototype.** Both models are general purpose. They can miss hazards and give incorrect answers. Never use an answer to establish road safety, structural stability or rescue priorities. The system does not dispatch assistance.

[Functions](#functions) · [Use cases](#use-cases) · [Architecture](#architecture) · [Training data](#training-data-and-model-provenance) · [Run locally](#run-locally) · [API](#api-and-data-handling) · [Tests](#tests)

## Functions

| Function | What you get |
| --- | --- |
| Preview a photo | Drag a file into the input area or browse for a replacement. |
| Ask a visual question | A short answer about one image. Each question is independent. |
| Inspect detections | A count, class labels, detection scores and a labeled image when boxes are available. |
| Review recent work | Up to ten recent questions, answers, token scores and timestamps in the dashboard. |
| Integrate another client | Multipart uploads, JSON results, session history and a health endpoint. |

## Use cases

| Context | Question to try | Follow-up for the reviewer |
| --- | --- | --- |
| Flood photo review | What is covering the street? | Check the original photo for reflections or shadows. |
| Storm cleanup inventory | What is lying across the road? | Compare the answer with other angles before labeling debris. |
| Response exercise | What vehicles are visible? | Compare vehicle names with the boxes and flag missed objects. |
| Dataset review | What color is the building? | Compare the answer with a human annotation and record disagreements. |

These are prompts to try. The system has no live incident feed, location lookup or access to conditions outside the frame.

### Writing a useful question

Ask about one visible attribute in plain English. For example, split “What happened here and when?” into observable questions such as “What is on the ground?” and “Is it daylight?” Include the subject each time because the model does not receive session history. Questions about water depth, hidden damage, individual identity or the cause of an event require evidence beyond a single photograph.

## Architecture

```mermaid
flowchart TD
    UI[Browser or API client] --> API[FastAPI]
    API --> Photo[Validated RGB image]
    Photo --> QA[BLIP VQA]
    API --> Q[Question tokens]
    Q --> QA
    Photo --> Detector[YOLOv8n]
    QA --> Text[Answer and token score]
    Text --> History[Session history]
    Text --> Response[JSON response]
    Detector --> Response
    Response --> UI
```

The two models see the same prepared scene. The server calls BLIP first, then YOLO. BLIP never sees the drawn boxes. The diagram shows data dependencies, and the calls run sequentially.

### Runtime characteristics

| Property | Behavior |
| --- | --- |
| Loading | Weights load on the first valid request and remain in process memory. |
| Compute | BLIP selects CUDA when available and CPU otherwise. Ultralytics selects its own device. |
| Concurrency | A process lock queues analyses so only one runs at a time per worker. |
| Output length | Greedy decoding stops at the end token or 32 new tokens. |
| Timing | The dashboard reports BLIP processing and generation time. Uploads, model loading, detection and response transfer add latency. |

### Code guide

| Component | Responsibility |
| --- | --- |
| [Application](backend/main.py) | Mount the dashboard and register routes. |
| [Analysis route](backend/routers/analyze.py) | Validate, orient and resize images, call both models and encode the overlay. |
| [VQA pipeline](backend/ml/model_pipeline.py) | Load BLIP, generate text and compute the token score. |
| [Detector](backend/ml/object_detection.py) | Extract labels, scores and bounding boxes. |
| [History service](backend/services/history_service.py) | Store recent answers by session. |
| [Dashboard script](frontend/script.js) | Submit requests and render results and errors. |
| [API tests](tests/test_api.py) | Exercise validation, isolation and optional real inference. |

## Training data and model provenance

**This project runs pretrained models.** The repository contains no disaster training corpus, optimizer, training job or custom fine-tuned weights. Uploads and corrections do not update the models. The information below describes the default upstream models. If you supply other weights, check their own model cards and training records.

### BLIP pretraining

The [BLIP paper by Li et al.](https://proceedings.mlr.press/v162/li22n.html) describes learning associations between pictures and language from image–text pairs. Its experiments use COCO, Visual Genome, Conceptual Captions, Conceptual 12M and SBU Captions, with additional LAION data in the larger setting. A captioning model produces alternative descriptions and a filter removes poorly matched captions. This process is called CapFilt.

The paper covers multiple experimental settings. The [Salesforce checkpoint card](https://huggingface.co/Salesforce/blip-vqa-base) identifies a ViT-base VQA model and does not provide a sample-by-sample training manifest.

### Visual question answering

Salesforce’s [VQA instructions](https://github.com/salesforce/BLIP#vqa) and [training configuration](https://github.com/salesforce/BLIP/blob/main/configs/vqa.yaml) use the following sources for task-specific learning.

- [VQA v2](https://visualqa.org/download.html) pairs COCO photographs with natural-language questions and human answers. The recipe includes the training and validation annotations.
- [Visual Genome](https://visualgenome.org/) contributes additional questions and answers grounded in images.

The model learns likely answers from these examples. Human agreement on everyday photographs does not establish accuracy on disaster imagery.

### Object detection

The default [YOLOv8n detection weights](https://docs.ultralytics.com/models/yolov8/) use [COCO](https://docs.ultralytics.com/datasets/detect/coco/). The detection task uses class labels and bounding boxes for 80 object categories. Examples include people, cars, buses and boats.

Floodwater, building collapse and fire severity are outside this label set. BLIP may mention water even when the detector returns no boxes. A box around a person conveys neither their condition nor their need for help.

## Limitations

Distant aerial views, smoke, darkness, occlusion and unusual perspectives may differ substantially from the training images. Small objects can disappear during resizing. A detector can miss people or count one object twice. BLIP can rely on common associations and answer a leading question even when the implied object is absent.

Inspect the original image before accepting a label. Record uncertain cases separately. For urgent decisions, defer to qualified responders and current field reports.

### Evaluating a new collection

1. Obtain permission to use the images. Record their source, event, viewpoint and usage restrictions.
2. Group near-duplicates and frames from the same event together. Hold out entire events for evaluation.
3. Have reviewers independently label visible objects and answer fixed questions. Allow “cannot tell” for ambiguous images.
4. Report answer agreement and detection precision and recall separately. State the matching rules, overlap threshold, sample sizes and results by scene type.
5. Record weight revisions, package versions, hardware and cold versus warm latency. Preserve a small set of reviewed failure cases.

No disaster-specific benchmark has been run for this repository.

## Example analysis

In a CPU smoke test with the Ultralytics sample `bus.jpg`, the question “What vehicle is in the picture?” produced **bus**. The dashboard displayed an **81% token score** and six detections including a bus scored at **87%**. Results may vary with weights and library versions.

The token score summarizes how strongly BLIP favored the generated words. The box score belongs to a specific YOLO detection. The two numbers measure different outputs. Neither is a probability that the scene is safe.

## Run locally

Use Python 3.12 and run these commands from the repository root. The first install command for PyTorch selects Linux CPU wheels. For CUDA or another platform, use the matching torch and torchvision pair from [PyTorch](https://pytorch.org/get-started/locally/) instead.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --port 8000
```

Open http://127.0.0.1:8000/ and select **Launch Analysis**. Choose a JPEG, PNG or WebP up to 10 MiB and 20 megapixels. Enter a question of up to 500 characters. Use **Initiate Scan**. Images are oriented and scaled to fit 1920 × 1920 before inference.

The first analysis downloads about 1.5 GB of weights. Allow several minutes, internet access and a writable cache. For offline inference set `BLIP_SOURCE` to a local [BLIP directory](https://huggingface.co/Salesforce/blip-vqa-base) containing the processor, tokenizer, configuration and model.safetensors. Set `YOLO_SOURCE` to a local yolov8n.pt path. Use trusted weights only. The dashboard uses external fonts and icons.

### Offline startup example

After downloading both sets of weights, start a new shell in the repository root. Activate the environment and replace the paths below with local paths. The offline flag prevents Hugging Face Hub requests.

```sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export BLIP_SOURCE=/path/to/blip-vqa-base
export YOLO_SOURCE=/path/to/yolov8n.pt
python -m uvicorn backend.main:app --port 8000
```

For the optional real-model test, run the test command in a shell with the same variables. The unit tests use small generated images and mocks and require no downloaded weights.

## Docker on CPU

```sh
docker build -t disaster-vqa .
docker run --rm -p 127.0.0.1:8000:8000 -v disaster-models:/models disaster-vqa
```

The named volume caches model files across runs. For predownloaded models, mount the BLIP directory at /blip and set `-e BLIP_SOURCE=/blip`. Mount the detection weights at /models/yolov8n.pt.

## API and data handling

Interactive documentation is at /docs. Example request with a local image:

```sh
curl -c cookies.txt -F image=@scene.jpg -F 'question=What vehicles are visible?' http://127.0.0.1:8000/api/analyze
curl -b cookies.txt 'http://127.0.0.1:8000/api/history?limit=10'
```

- POST /api/analyze returns answer, model, inference_time_ms (BLIP only, excluding loading), confidence and risk_level. Confidence is the geometric mean of greedy token probabilities excluding special tokens. It is not calibrated for correctness. Risk is always Unassessed.
- detected_objects contains labels, scores and pixel boxes [left, top, right, bottom] on the resized image. annotated_image is a JPEG data URL if detections exist. An empty list means no detections. A null value means detection failed. BLIP failure returns HTTP 503 with no answer.
- GET /api/history accepts limits from 1 to 100. A session cookie scopes the results. One process holds the last 100 successful entries across sessions in memory, without images. Restarting clears them.
- GET /api/health reports process health and whether each model has loaded. Models load on demand.

Use one worker. Inference is serialized to limit memory use. Keep the service private. Before exposing it to others, add authentication, TLS, request body limits at the proxy and rate limiting. Review third-party model and Ultralytics licenses before redistribution.

### Analysis contract

Send `multipart/form-data` with an `image` file and a nonblank `question` string. The server trims surrounding whitespace. The example below is one detection extracted from an illustrative JSON response.

```json
{"label": "bus", "confidence": 0.87, "box": [20, 230, 800, 740]}
```

The origin is the top-left of the oriented, resized image. X increases to the right and Y increases downward. Use the returned overlay to display detections directly. To draw on an oriented full-size photo, scale X and Y by their respective full-size to resized dimension ratios.

### Troubleshooting

| Symptom | Action |
| --- | --- |
| HTTP 400 | Re-export a corrupt or unsupported file as a still JPEG, PNG or WebP. |
| HTTP 413 | Check both compressed file size and pixel count. Resize the image before uploading. |
| HTTP 422 | Supply both form fields and check the question length or history limit. |
| HTTP 503 | Inspect server logs, model paths, download access and available memory. |
| Answer without detection service | Check the YOLO weight path and Ultralytics installation. |
| Empty history | Reuse the same cookie and worker. Restarting the process clears history. |
| Models unloaded on startup | Submit a valid analysis before checking the health flags again. |

### Handling sensitive images

Use authorized images and remove identifying details before upload. Model inference runs on the server. The browser sends the photo and question to that server, which may be remote. Multipart processing can temporarily spool uploads to disk. The application keeps no photo archive.

Anyone with a valid session cookie may retrieve that session’s recent text. Do not share `cookies.txt`. Closing a tab does not erase server memory. Avoid putting names, addresses or other sensitive identifiers in questions.

## Tests

```sh
python -m pip install httpx
python -m unittest discover -s tests -v
RUN_MODELS=1 python -m unittest discover -s tests -v
```

The second run also checks the real models against the bus photo packaged with Ultralytics. This is a functional check, not a disaster accuracy benchmark.

## Licensing

The [repository license](LICENSE) covers this project’s source. Check the [BLIP model card](https://huggingface.co/Salesforce/blip-vqa-base), [Ultralytics licensing options](https://www.ultralytics.com/license) and [COCO terms](https://cocodataset.org/#termsofuse) separately when planning distribution or reuse of model weights and images.

## Author

Gautam N Chipkar · B.E – Artificial Intelligence & Data Science
