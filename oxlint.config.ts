import {linter as defaults} from './oxc.config.ts';

// Project-specific Oxlint overrides.
const rules: Partial<typeof defaults.rules> = {};

const config = {
	...defaults,
	rules: {...defaults.rules, ...rules},
	ignorePatterns: [...defaults.ignorePatterns],
};

export default config;
