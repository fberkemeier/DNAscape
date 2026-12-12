export default {
  template: `
    <div class="dn-color-picker" :data-dn-view="view">
      <q-color :key="view" v-model="color" no-footer
        :format-model="formatModel"
        :default-view="view === 'spectrum' ? 'spectrum' : 'palette'"
        :palette="view === 'dnascape' ? brandPalette : undefined"
        @change="commit" />
      <q-btn v-if="view === 'spectrum'" flat dense round icon="colorize" :ripple="false"
        class="dn-color-picker-eyedropper" aria-label="Pick colour from screen"
        :aria-description="screenPickerHint" :data-dn-hint="screenPickerHint"
        :disable="!screenPickerSupported || picking" :aria-busy="picking"
        @click.stop="pickScreenColor" />
      <q-tabs v-model="view" dense align="justify" class="dn-color-picker-tabs">
        <q-tab name="palette" icon="style" :ripple="false" aria-label="Colour palette" />
        <q-tab name="spectrum" icon="gradient" :ripple="false" aria-label="Colour spectrum" />
        <q-tab name="dnascape" :ripple="false" aria-label="DNAscape colours">
          <img :src="brandIcon" alt="" class="dn-color-picker-logo" />
        </q-tab>
      </q-tabs>
    </div>`,
  props: {
    modelValue: String,
    formatModel: {type: String, default: 'hex'},
    defaultView: {type: String, default: 'palette'},
    brandPalette: Array,
    brandIcon: String,
  },
  emits: ['change'],
  data() {
    return {
      view: this.defaultView,
      color: this.modelValue,
      screenPickerSupported: window.isSecureContext && typeof window.EyeDropper === 'function',
      picking: false,
      pickController: null,
    };
  },
  computed: {
    screenPickerHint() {
      if (!window.isSecureContext) return 'Screen colour picking needs HTTPS or localhost.';
      return this.screenPickerSupported
        ? 'Pick a colour from anywhere on the screen.'
        : 'Screen colour picking is unavailable in this browser.';
    },
  },
  beforeUnmount() {
    this.pickController?.abort();
  },
  watch: {
    modelValue(value) { this.color = value; },
  },
  methods: {
    async pickScreenColor() {
      if (!this.screenPickerSupported || this.picking) return;
      const controller = new AbortController();
      this.pickController = controller;
      this.picking = true;
      try {
        // Open directly from the click so the browser keeps user activation.
        const result = await new window.EyeDropper().open({signal: controller.signal});
        if (!controller.signal.aborted && /^#[0-9a-f]{6}$/i.test(result?.sRGBHex)) {
          this.commit(result.sRGBHex.toLowerCase());
        }
      } catch (error) {
        if (error?.name !== 'AbortError' && !controller.signal.aborted) {
          this.$q.notify({type: 'warning', message: 'Could not pick a screen colour. Try again.'});
        }
      } finally {
        if (this.pickController === controller) {
          this.pickController = null;
          this.picking = false;
        }
      }
    },
    commit(value) {
      this.color = value;
      this.$emit('change', value);
    },
  },
};
