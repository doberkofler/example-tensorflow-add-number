import * as readline from 'node:readline/promises';
import * as tf from '@tensorflow/tfjs';
import {loadModelFromDirectory} from './modelStorage.ts';

const predictSum = (model: tf.LayersModel, a: number, b: number): number => {
	const input = tf.tensor2d([[a, b]]);
	try {
		const result = model.predict(input);
		const predictions = Array.isArray(result) ? result : [result];
		const [prediction] = predictions;
		if (!prediction) {
			throw new Error('Model returned no prediction');
		}
		try {
			prediction.print();
			const [sum] = prediction.dataSync();
			if (sum === undefined) {
				throw new Error('Model returned an empty prediction');
			}
			return sum;
		} finally {
			prediction.dispose();
		}
	} finally {
		input.dispose();
	}
};

const parseNumbers = (input: string): readonly [number, number] => {
	const numbers = input.trim().split(/\s+/u).map(Number);
	const [a, b] = numbers;
	if (numbers.length !== 2 || a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) {
		throw new Error('Please enter exactly two natural numbers.');
	}
	return [a, b];
};

const main = async (): Promise<void> => {
	const rl = readline.createInterface({input: process.stdin, output: process.stdout});
	try {
		const input = await rl.question('Enter two natural numbers to add (e.g., "5 7"): ');
		const [a, b] = parseNumbers(input);
		const model = await loadModelFromDirectory('./saved_model');
		process.stdout.write('Model loaded successfully!\n');
		try {
			const sum = predictSum(model, a, b);
			process.stdout.write(`The predicted sum of ${a} + ${b} is: ${sum}\n`);
		} finally {
			model.dispose();
		}
	} finally {
		rl.close();
	}
};

try {
	await main();
} catch (error: unknown) {
	const message = error instanceof Error ? (error.stack ?? error.message) : String(error);
	process.stderr.write(`${message}\n`);
	process.exitCode = 1;
}
