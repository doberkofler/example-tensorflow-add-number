import * as tf from '@tensorflow/tfjs';
import {saveModelToDirectory} from './modelStorage.ts';

type TrainingData = {
	inputs: tf.Tensor2D;
	outputs: tf.Tensor2D;
};

const createModel = (): tf.Sequential => {
	const model = tf.sequential();
	model.add(tf.layers.dense({units: 1, inputShape: [2]}));
	model.compile({
		optimizer: tf.train.adam(0.01),
		loss: 'meanSquaredError',
	});
	return model;
};

const generateTrainingData = (numExamples: number): TrainingData => {
	const inputs: number[][] = [];
	const outputs: number[][] = [];
	for (let i = 0; i < numExamples; i += 1) {
		const a = Math.floor(Math.random() * 100);
		const b = Math.floor(Math.random() * 100);
		inputs.push([a, b]);
		outputs.push([a + b]);
	}
	return {inputs: tf.tensor2d(inputs), outputs: tf.tensor2d(outputs)};
};

const trainModel = async (model: tf.LayersModel, data: TrainingData): Promise<void> => {
	await model.fit(data.inputs, data.outputs, {
		epochs: 100,
		batchSize: 32,
		verbose: 2,
	});
	process.stdout.write('Model training complete.\n');
};

const main = async (): Promise<void> => {
	const model = createModel();
	const data = generateTrainingData(10_000);
	try {
		await trainModel(model, data);
		await saveModelToDirectory(model, './saved_model');
		process.stdout.write('Model saved successfully\n');
	} finally {
		data.inputs.dispose();
		data.outputs.dispose();
		model.dispose();
	}
};

try {
	await main();
} catch (error: unknown) {
	const message = error instanceof Error ? (error.stack ?? error.message) : String(error);
	process.stderr.write(`${message}\n`);
	process.exitCode = 1;
}
