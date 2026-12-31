import * as fs from 'node:fs/promises';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import {z} from 'zod';

const WeightSpecSchema = z.object({
	name: z.string(),
	shape: z.array(z.number()),
	dtype: z.enum(['float32', 'int32', 'bool', 'string', 'complex64']),
	group: z.enum(['model', 'optimizer']).optional(),
});

const SavedModelSchema = z.object({
	modelTopology: z.record(z.string(), z.unknown()),
	format: z.string().optional(),
	generatedBy: z.string().optional(),
	convertedBy: z.string().nullable().optional(),
	weightsManifest: z.array(
		z.object({
			paths: z.array(z.string()),
			weights: z.array(WeightSpecSchema),
		}),
	),
});

const toWeightBuffer = (weightData: ArrayBuffer | ArrayBuffer[]): Buffer => {
	const parts = Array.isArray(weightData) ? weightData.map((part) => Buffer.from(part)) : [Buffer.from(weightData)];
	return Buffer.concat(parts);
};

export const saveModelToDirectory = async (model: tf.LayersModel, directory: string): Promise<void> => {
	const modelDirectory = path.resolve(directory);
	await fs.mkdir(modelDirectory, {recursive: true});
	await model.save(
		tf.io.withSaveHandler(async (artifacts) => {
			const {modelTopology, weightSpecs, weightData} = artifacts;
			if (modelTopology === undefined || modelTopology instanceof ArrayBuffer || weightSpecs === undefined || weightData === undefined) {
				throw new Error('Model artifacts are incomplete');
			}
			const weightBuffer = toWeightBuffer(weightData);
			const savedModel = {
				modelTopology,
				weightsManifest: [{paths: ['weights.bin'], weights: weightSpecs}],
				...(artifacts.format === undefined ? {} : {format: artifacts.format}),
				...(artifacts.generatedBy === undefined ? {} : {generatedBy: artifacts.generatedBy}),
				...(artifacts.convertedBy === undefined ? {} : {convertedBy: artifacts.convertedBy}),
			};
			await fs.writeFile(path.join(modelDirectory, 'weights.bin'), weightBuffer);
			await fs.writeFile(path.join(modelDirectory, 'model.json'), JSON.stringify(savedModel));
			return {
				modelArtifactsInfo: {
					dateSaved: new Date(),
					modelTopologyType: 'JSON',
					weightDataBytes: weightBuffer.byteLength,
				},
			};
		}),
	);
};

export const loadModelFromDirectory = async (directory: string): Promise<tf.LayersModel> => {
	const modelDirectory = path.resolve(directory);
	const model = await tf.loadLayersModel({
		load: async () => {
			const parsed: unknown = JSON.parse(await fs.readFile(path.join(modelDirectory, 'model.json'), 'utf8'));
			const savedModel = SavedModelSchema.parse(parsed);
			const [manifestGroup] = savedModel.weightsManifest;
			if (manifestGroup === undefined || savedModel.weightsManifest.length !== 1) {
				throw new Error('Model must contain exactly one weights manifest group');
			}
			const [weightFilePath] = manifestGroup.paths;
			if (weightFilePath === undefined || weightFilePath.length === 0 || manifestGroup.paths.length !== 1) {
				throw new Error('Model must contain exactly one weights file');
			}
			const weightBuffer = await fs.readFile(path.join(modelDirectory, weightFilePath));
			const weightData = new ArrayBuffer(weightBuffer.byteLength);
			new Uint8Array(weightData).set(weightBuffer);
			const weightSpecs = manifestGroup.weights.map((entry) =>
				entry.group === undefined
					? {name: entry.name, shape: entry.shape, dtype: entry.dtype}
					: {name: entry.name, shape: entry.shape, dtype: entry.dtype, group: entry.group},
			);
			return {
				modelTopology: savedModel.modelTopology,
				weightSpecs,
				weightData,
				...(savedModel.format === undefined ? {} : {format: savedModel.format}),
				...(savedModel.generatedBy === undefined ? {} : {generatedBy: savedModel.generatedBy}),
				...(savedModel.convertedBy === undefined ? {} : {convertedBy: savedModel.convertedBy}),
			};
		},
	});
	return model;
};
