/*
 ***************************************************
 ******************** CONSTANTS ********************
 ***************************************************
 */

const STATUS = document.getElementById('status');
const VIDEO = document.getElementById('webcam');
const ENABLE_CAM_BUTTON = document.getElementById('enableCam');
const DISABLE_CAM_BUTTON = document.getElementById('disableCam');
const ADD_CLASS_BUTTON = document.getElementById('newClass');
const EPOCHS_INPUT = document.getElementById('insertEpochs');
const TRAIN_BUTTON = document.getElementById('train');
const START_PREDICTION_BUTTON = document.getElementById('startPrediction');
const STOP_PREDICTION_BUTTON = document.getElementById('stopPrediction');
const EXPORT_BUTTON = document.getElementById('export');
const RESET_BUTTON = document.getElementById('reset');

const MOBILE_NET_INPUT_WIDTH = 224;
const MOBILE_NET_INPUT_HEIGHT = 224;
const CLASS_NAMES = [];

/*
 ***************************************************
 ******************** VARIABLES ********************
 ***************************************************
 */

let isTrained = false;
let doPredict = false;
let modelLoaded = false;
let mobileNet = undefined;
let model = undefined;
let videoPlaying = false;
let trainingDataInputs = [];
let trainingDataOutputs = [];
let exampleCount = [];
let statusMessages = []; // [Cámara, MobileNet, clase1, clase2, ...]
let imageId = 0;

let parameters = {
	network: '',
	batch_size: 32,
	epochs: 60,
};

/*
 ***************************************************
 ***************** EVENT LISTENERS *****************
 ***************************************************
 */

ENABLE_CAM_BUTTON.addEventListener('click', enableCam);
DISABLE_CAM_BUTTON.addEventListener('click', disableCam);
ADD_CLASS_BUTTON.addEventListener('click', addClass);
TRAIN_BUTTON.addEventListener('click', train);
START_PREDICTION_BUTTON.addEventListener('click', startPrediction);
STOP_PREDICTION_BUTTON.addEventListener('click', stopPrediction);
EXPORT_BUTTON.addEventListener('click', exportImages);
RESET_BUTTON.addEventListener('click', reset);

/*
 ***************************************************
 ******************** FUNCTIONS ********************
 ***************************************************
 */

window.onload = function () {
	statusMessages[0] = 'Cámara apagada';
	statusMessages[1] = 'Cargando modelo...';

	TRAIN_BUTTON.disabled = true;

	if (!isTrained) {
		START_PREDICTION_BUTTON.disabled = true;
	}

	printStatus();
};

async function loadMobileNetFeatureModel() {
	const URL =
		'https://tfhub.dev/google/tfjs-model/imagenet/mobilenet_v3_small_100_224/feature_vector/5/default/1';

	mobileNet = await tf.loadGraphModel(URL, { fromTFHub: true });

	tf.tidy(function () {
		let answer = mobileNet.predict(
			tf.zeros([1, MOBILE_NET_INPUT_HEIGHT, MOBILE_NET_INPUT_WIDTH, 3])
		);
	});

	modelLoaded = true;

	if (videoPlaying) {
		let buttons = document.getElementsByClassName('dataCollector');

		// enable all the class buttons to collect images
		for (let i = 0; i < buttons.length; i++) {
			buttons[i].disabled = false;
		}
	}

	statusMessages[1] = 'Modelo cargado satisfactoriamente';

	printStatus();
}

loadMobileNetFeatureModel();

function enableCam() {
	if (hasGetUserMedia()) {
		// activate the webcam
		navigator.mediaDevices
			.getUserMedia({ video: true })
			.then(function (stream) {
				VIDEO.srcObject = stream;
				VIDEO.addEventListener('loadeddata', function () {
					videoPlaying = true;
					ENABLE_CAM_BUTTON.classList.add('removed');
					DISABLE_CAM_BUTTON.classList.remove('removed');

					// enable all the class buttons to collect images
					if (modelLoaded) {
						let buttons =
							document.getElementsByClassName('dataCollector');

						for (let i = 0; i < buttons.length; i++) {
							buttons[i].disabled = false;
						}
					}
				});
			});
		statusMessages[0] = 'Cámara encendida';
		printStatus();
	} else {
		console.warn('getUserMedia() no esta soportado por su navegador');
	}
}

function disableCam() {
	// deactivate the webcam
	navigator.mediaDevices
		.getUserMedia({ video: true })
		.then(function (stream) {
			VIDEO.srcObject = null;
			videoPlaying = false;
			ENABLE_CAM_BUTTON.classList.remove('removed');
			DISABLE_CAM_BUTTON.classList.add('removed');

			let buttons = document.getElementsByClassName('dataCollector');

			// disable all the class buttons to collect images
			for (let i = 0; i < buttons.length; i++) {
				buttons[i].disabled = true;
			}
		});
	statusMessages[0] = 'Cámara apagada';
	printStatus();
}

function addClass() {
	let text = document.getElementById('insertClass');

	let classUsed = function () {
		for (let i = 0; i < CLASS_NAMES.length; i++) {
			if (text.value == CLASS_NAMES[i]) {
				return true;
			}
		}
		return false;
	};

	if (classUsed()) {
		alert(`La clase ${text.value} ya esta cargada`);
		text.value = '';
		return;
	}

	if (text.value !== '') {
		let container = document.getElementById('classContainer');
		let div = document.createElement('div');
		let button = document.createElement('button');
		let value = CLASS_NAMES.length;

		button.textContent = text.value;
		button.classList.add('dataCollector');
		button.setAttribute('data-1hot', value);
		button.setAttribute('data-name', text.value);

		div.id = text.value;
		div.classList.add('classButton');

		if (!videoPlaying || !modelLoaded) {
			button.disabled = true;
		}

		button.addEventListener('click', gatherDataForClass);
		CLASS_NAMES.push(button.getAttribute('data-name'));
		container.appendChild(div);
		div.appendChild(button);
		exampleCount[value] = 0;

		statusMessages.push(text.value + ': ' + '0 imagenes');
		printStatus();

		text.value = '';
	}
}

function gatherDataForClass() {
	let classNumber = parseInt(this.getAttribute('data-1hot'));

	if (videoPlaying) {
		// Create the new structure of a image

		// fetch the div of the current class
		let div = document.getElementById(CLASS_NAMES[classNumber]);

		let imageDiv = document.createElement('div');
		imageDiv.id = imageId;
		imageDiv.classList.add('imageDiv');

		let canvas = document.createElement('canvas');
		canvas.width = VIDEO.videoWidth;
		canvas.height = VIDEO.videoHeight;
		canvas
			.getContext('2d')
			.drawImage(VIDEO, 0, 0, canvas.width, canvas.height);
		imageDiv.appendChild(canvas);

		let button = document.createElement('button');
		button.classList.add('removeImage');
		button.innerText = 'Eliminar imagen';

		button.addEventListener('click', (event) => {
			removeImage(event, classNumber);
		});

		imageDiv.appendChild(button);
		div.appendChild(imageDiv);

		// create the features for tf
		let imageFeatures = tf.tidy(function () {
			let videoFrameAsTensor = tf.browser.fromPixels(canvas);
			let resizedTensorFrame = tf.image.resizeBilinear(
				videoFrameAsTensor,
				[MOBILE_NET_INPUT_HEIGHT, MOBILE_NET_INPUT_WIDTH],
				true
			);
			let normalizedTensorFrame = resizedTensorFrame.div(255);
			return mobileNet
				.predict(normalizedTensorFrame.expandDims())
				.squeeze();
		});

		trainingDataInputs.push({ id: imageId, feature: imageFeatures });
		trainingDataOutputs.push(classNumber);

		console.log(
			`Imagen añadida de la clase ${CLASS_NAMES[classNumber]}. trainingDataInputs.length: ${trainingDataInputs.length}. trainingDataOutputs: ${trainingDataOutputs}`
		);

		imageId++;

		exampleCount[classNumber]++;

		statusMessages[2 + classNumber] =
			CLASS_NAMES[classNumber] +
			': ' +
			exampleCount[classNumber] +
			' imagenes';

		printStatus();

		let enable_train_button = true;

		if (CLASS_NAMES.length >= 2) {
			for (let i = 0; i < CLASS_NAMES.length; i++) {
				if (exampleCount[i] == 0) {
					enable_train_button = false;
					break;
				}
			}
		} else {
			enable_train_button = false;
		}

		let train_button = document.getElementById('train');

		if (enable_train_button) {
			train_button.removeAttribute('disabled');
		} else {
			train_button.setAttribute('disabled', true);
		}
	}
}

function removeImage(event, classNumber) {
	let button = event.target;
	let imageDiv = button.parentNode;

	// remove the tensor
	const index = trainingDataInputs.findIndex(
		(element) => imageDiv.id == element.id
	);

	let newTrainingDataInputs = trainingDataInputs.filter(
		(element) => imageDiv.id != element.id
	);

	trainingDataInputs = newTrainingDataInputs;

	// remove the output class
	trainingDataOutputs.splice(index, 1);

	console.log(
		`Imagen eliminada de la clase ${CLASS_NAMES[classNumber]}. trainingDataInputs.length: ${trainingDataInputs.length}. trainingDataOutputs: ${trainingDataOutputs}`
	);

	// update the count element
	exampleCount[classNumber]--;

	// update the status info
	statusMessages[2 + classNumber] =
		CLASS_NAMES[classNumber] +
		': ' +
		exampleCount[classNumber] +
		' imagenes';

	printStatus();

	// check constraints for train and predict
	let enable_train_button = true;

	if (CLASS_NAMES.length >= 2) {
		for (let i = 0; i < CLASS_NAMES.length; i++) {
			if (exampleCount[i] == 0) {
				enable_train_button = false;
				break;
			}
		}
	} else {
		enable_train_button = false;
	}

	let train_button = document.getElementById('train');

	if (enable_train_button) {
		train_button.disabled = false;
	} else {
		train_button.disabled = true;
	}

	// remove the div from de ui
	imageDiv.remove();
}

async function train() {
	parameters.epochs = parseInt(EPOCHS_INPUT.value);

	if (isNaN(parameters.epochs) || parameters.epochs === 0) {
		parameters.epochs = 60;
	}

	console.log(`Entrenando con ${parameters.epochs} épocas`);

	STATUS.innerText = `Entrenando con ${parameters.epochs} épocas`;

	let features = trainingDataInputs.map((element) => element.feature);

	tf.util.shuffleCombo(features, trainingDataOutputs);

	let outputAsTensor = tf.tensor1d(trainingDataOutputs, 'int32');
	let oneHotOutputs = tf.oneHot(outputAsTensor, CLASS_NAMES.length);
	let inputAsTensor = tf.stack(features);

	model = NN();
	printMemoryData();

	let results = await model.fit(inputAsTensor, oneHotOutputs, {
		shuffle: true,
		batch_size: parameters.batch_size,
		epochs: parameters.epochs,
		callbacks: { onEpochEnd: logProgress },
	});

	outputAsTensor.dispose();
	oneHotOutputs.dispose();
	inputAsTensor.dispose();

	isTrained = true;

	START_PREDICTION_BUTTON.disabled = false;
	EPOCHS_INPUT.value = '';

	STATUS.innerText = 'Entrenamiento finalizado';
}

function startPrediction() {
	doPredict = true;
	STOP_PREDICTION_BUTTON.classList.remove('removed');
	START_PREDICTION_BUTTON.classList.add('removed');

	let buttons = document.getElementsByClassName('dataCollector');

	for (let i = 0; i < buttons.length; i++) {
		buttons[i].disabled = true;
	}

	predictionLoop();
}

function predictionLoop() {
	// if the camera is off stop the prediction
	if (!videoPlaying) {
		stopPrediction();
		return;
	}

	if (isTrained && doPredict) {
		tf.tidy(function () {
			let videoFrameAsTensor = tf.browser.fromPixels(VIDEO).div(255);
			let resizedTensorFrame = tf.image.resizeBilinear(
				videoFrameAsTensor,
				[MOBILE_NET_INPUT_HEIGHT, MOBILE_NET_INPUT_WIDTH],
				true
			);
			let imageFeatures = mobileNet.predict(
				resizedTensorFrame.expandDims()
			);

			let prediction = model.predict(imageFeatures).squeeze();
			let highestIndex = prediction.argMax().arraySync();
			let predictionArray = prediction.arraySync();

			STATUS.innerText =
				'Predicción: ' +
				CLASS_NAMES[highestIndex] +
				' con ' +
				Math.floor(predictionArray[highestIndex] * 100) +
				'% de confianza';
		});

		window.requestAnimationFrame(predictionLoop);
	}
}

function stopPrediction() {
	doPredict = false;

	TRAIN_BUTTON.disabled = false;
	START_PREDICTION_BUTTON.classList.remove('removed');
	STOP_PREDICTION_BUTTON.classList.add('removed');

	let buttons = document.getElementsByClassName('dataCollector');

	for (let i = 0; i < buttons.length; i++) {
		buttons[i].disabled = false;
	}

	STATUS.innerText = 'Predicción detenida\n';

	for (let i = 0; i < statusMessages.length; i++) {
		STATUS.innerText += statusMessages[i] + '\n';
	}
}

function exportImages() {
	let zip = new JSZip();
	let blobPromises = [];

	for (let i = 0; i < CLASS_NAMES.length; i++) {
		// create a folder for each class
		let folder = zip.folder(CLASS_NAMES[i]);
		let className = document.getElementById(CLASS_NAMES[i]);

		for (let j = 1; j < className.children.length; j++) {
			// create a file in the correct folder for each image
			let canvas = className.children[j].firstChild;

			let canvasPromise = new Promise((resolve, reject) => {
				canvas.toBlob(
					function (blob) {
						folder.file(`image_${i}.jpg`, blob);
						resolve();
					},
					'image/jpg',
					1
				);
			});
			blobPromises.push(canvasPromise);
		}
	}

	// when all the files have been created, download the zip
	Promise.all(blobPromises)
		.then(() => {
			return zip.generateAsync({ type: 'blob' });
		})
		.then(function (content) {
			saveAs(content, 'imagenes.zip');
		});
}

function reset() {
	exampleCount.length = 0;
	isTrained = false;
	doPredict = false;

	for (let i = 0; i < trainingDataInputs.length; i++) {
		trainingDataInputs[i].feature.dispose();
	}

	let container = document.getElementById('classContainer');
	container.innerHTML = '';

	trainingDataInputs.length = 0;
	trainingDataOutputs.length = 0;
	CLASS_NAMES.length = 0;

	if (videoPlaying) {
		statusMessages[0] = 'Cámara encendida';
	} else {
		statusMessages[0] = 'Cámara apagada';
	}

	statusMessages.length = 2;

	printStatus();

	TRAIN_BUTTON.disabled = true;
	START_PREDICTION_BUTTON.disabled = true;
	START_PREDICTION_BUTTON.classList.remove('removed');
	STOP_PREDICTION_BUTTON.classList.add('removed');
}

/*
 ***************************************************
 ********************** MODELS *********************
 ***************************************************
 */

function NN() {
	let model = tf.sequential();

	model.add(
		tf.layers.dense({ inputShape: [1024], units: 128, activation: 'relu' })
	);
	model.add(
		tf.layers.dense({ units: CLASS_NAMES.length, activation: 'softmax' })
	);

	model.summary();

	model.compile({
		optimizer: 'adam',
		loss:
			CLASS_NAMES === 2
				? 'binaryCrossEntropy'
				: 'categoricalCrossentropy',
		metrics: ['accuracy'],
	});

	return model;
}

/*
 ***************************************************
 *********************** MISC **********************
 ***************************************************
 */

// check if the browser support the camera activation
function hasGetUserMedia() {
	return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

function printStatus() {
	STATUS.innerText = '';

	for (let i = 0; i < statusMessages.length; i++) {
		STATUS.innerText += statusMessages[i] + '\n';
	}
}

function logProgress(epoch, logs) {
	console.log('Data for epoch ' + epoch, logs);
}

function printMemoryData() {
	console.log('Tensors in memory: ' + tf.memory().numTensors);
	console.log('KB used: ' + tf.memory().numBytes / 1024);
	console.log('KB in GPU used: ' + tf.memory().numBytesInGPU / 1024 + '\n');
}
