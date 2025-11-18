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
const RESET_BUTTON = document.getElementById('reset');
const TRAIN_BUTTON = document.getElementById('train');
const CLASS_NAMES = [];
const WIDTH = 640;
const HEIGHT = 480;
const EPOCHS = 1;

/*
 ***************************************************
 ******************** VARIABLES ********************
 ***************************************************
 */

let videoPlaying = false;
let trainingDataInputs = [];
let trainingDataOutputs = [];
let exampleCount = [];
let predict = false;

/*
 ***************************************************
 ***************** EVENT LISTENERS *****************
 ***************************************************
 */

ENABLE_CAM_BUTTON.addEventListener('click', enableCam);
DISABLE_CAM_BUTTON.addEventListener('click', disableCam);
ADD_CLASS_BUTTON.addEventListener('click', addClass);
TRAIN_BUTTON.addEventListener('click', trainAndPredict);
RESET_BUTTON.addEventListener('click', reset);

// check if the browser support the camera activation
function hasGetUserMedia() {
	return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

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
					STATUS.innerText = 'Cámara encendida';

					for (let i = 0; i < CLASS_NAMES.length; i++) {
						STATUS.innerText +=
							'\n' +
							CLASS_NAMES[i] +
							': ' +
							exampleCount[i] +
							' imagenes';
					}
				});
			});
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
			STATUS.innerText = 'Cámara apagada';

			for (let i = 0; i < CLASS_NAMES.length; i++) {
				STATUS.innerText +=
					'\n' +
					CLASS_NAMES[i] +
					': ' +
					exampleCount[i] +
					' imagenes';
			}
		});
}

function addClass() {
	let container = document.getElementById('classContainer');
	let button = document.createElement('button');
	let value = CLASS_NAMES.length;
	let text = document.getElementById('insertClass');

	if (text.value !== '') {
		button.textContent = text.value;
		button.classList.add('dataCollector');
		button.setAttribute('data-1hot', value);
		button.setAttribute('data-name', text.value);
		button.addEventListener('click', gatherDataForClass);
		CLASS_NAMES.push(button.getAttribute('data-name'));
		container.appendChild(button);
		exampleCount[value] = 0;
		STATUS.innerText += '\n' + text.value + ': ' + '0 imagenes';
		text.value = '';
	}
}

function gatherDataForClass() {
	let classNumber = parseInt(this.getAttribute('data-1hot'));

	if (videoPlaying) {
		let imageFeatures = tf.tidy(function () {
			let videoFrameAsTensor = tf.browser.fromPixels(VIDEO);
			return videoFrameAsTensor.div(255);
		});

		trainingDataInputs.push(imageFeatures);
		trainingDataOutputs.push(classNumber);

		exampleCount[classNumber]++;

		STATUS.innerText = 'Recolectando imágenes';

		for (let i = 0; i < CLASS_NAMES.length; i++) {
			STATUS.innerText +=
				'\n' + CLASS_NAMES[i] + ': ' + exampleCount[i] + ' imagenes';
		}
	}
	printMemoryData();
}

async function trainAndPredict() {
	predict = false;

	let outputAsTensor = tf.tensor1d(trainingDataOutputs, 'int32');
	let oneHotOutputs = tf.oneHot(outputAsTensor, CLASS_NAMES.length);
	let inputAsTensor = tf.stack(trainingDataInputs);

	console.log(inputAsTensor);

	console.log(trainingDataInputs);
	console.log(inputAsTensor.shape);

    let model = NN();

    printMemoryData();

	/*let results = await model.fit(inputAsTensor, oneHotOutputs, {
		batch_size: 5,
		epochs: EPOCHS,
		callbacks: { onEpochEnd: logProgress },
	});*/

	outputAsTensor.dispose();
	oneHotOutputs.dispose();
	inputAsTensor.dispose();

	for (let i = 0; i < trainingDataInputs.length; i++) {
		trainingDataInputs[i].dispose();
	}

	trainingDataInputs.length = 0;
	trainingDataOutputs.length = 0;

	predict = true;
	predictLoop();
    model.dispose();
}

function logProgress(epoch, logs) {
	console.log('Data for epoch ' + epoch, logs);
}

function predictLoop() {
	console.log('Predict Loop');
}

function reset() {
	exampleCount.length = 0;

	for (let i = 0; i < trainingDataInputs.length; i++) {
		trainingDataInputs[i].dispose();
	}

	let container = document.getElementById('classContainer');
	container.innerHTML = '';

	trainingDataInputs.length = 0;
	trainingDataOutputs.length = 0;
	CLASS_NAMES.length = 0;

	if (videoPlaying) {
		STATUS.innerText = 'Cámara encendida';
	} else {
		STATUS.innerText = 'Cámara apagada';
	}

	printMemoryData();
}

function printMemoryData() {
	console.log('Tensors in memory: ' + tf.memory().numTensors);
	console.log('KB used: ' + tf.memory().numBytes / 1024);
	console.log('KB in GPU used: ' + tf.memory().numBytesInGPU / 1024 + '\n');
}

/*
 ***************************************************
 ********************** MODELS *********************
 ***************************************************
 */

function NN() {
	let model = tf.sequential();

	model.add(
		tf.layers.inputLayer({
			inputShape: [HEIGHT, WIDTH, 3],
		})
	);

	model.add(tf.layers.flatten());
	model.add(tf.layers.dense({ units: 64, activation: 'relu' }));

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

