/**
 * Builds the Google Form of the user test in Indonesian (decisions D29 to D31).
 * The English source text is docs/recording/user_test.md. The Indonesian text keeps its meaning.
 * The form holds the consent, the questions on the person, the 9 statements, and the 4 short answers.
 * The task form of the tester stays on paper.
 *
 * Run createUserTestForm one time at script.google.com. The execution log shows the two links of the form.
 */

const TITLE = 'Uji pengguna: fleet monitor';
const DESCRIPTION = 'Proyek akhir COMP6826001 Deep Learning, BINUS University. ' +
  'Dalam tes ini, Anda berperan sebagai supervisor armada dan memakai fleet monitor di laptop tim. ' +
  'Form ini tidak meminta nama Anda.';

const CONSENT = [
  'Anda memakai fleet monitor di laptop tim. Tidak ada kamera yang merekam Anda.',
  'Tester mencatat hasil setiap tugas dan catatan singkat. Fleet monitor mencatat waktu respons Anda untuk setiap alert.',
  'Anda menulis jawaban Anda di form ini.',
  'Data memakai kode peserta, bukan nama. Data disimpan di akun Google dan komputer pribadi tim, dan tidak dibagikan secara publik.',
  'Laporan menyajikan hasil semua peserta secara bersama, tanpa nama.',
  'Anda boleh berhenti kapan saja tanpa memberi alasan.',
  'Data dihapus setelah mata kuliah selesai.',
];
const CONSENT_QUESTION = 'Saya setuju mengikuti tes ini dan setuju jawaban saya dipakai dalam laporan.';

const EXPERIENCE = 'Apakah Anda punya pengalaman dengan armada kendaraan, ruang kontrol, atau layar dengan banyak kamera?';
const PAUSE = 'Biarkan halaman ini tetap terbuka. Kerjakan tugas bersama tester di laptop. ' +
  'Setelah semua tugas selesai, klik Berikutnya.';

const SCALE_HELP = 'Isi bagian ini setelah semua tugas selesai. Beri nilai 1 sampai 5 untuk setiap pernyataan. ' +
  '1 berarti sama sekali tidak setuju. 5 berarti setuju sepenuhnya.';
const LOW = 'Sama sekali tidak setuju';
const HIGH = 'Setuju sepenuhnya';
const STATEMENTS = [
  'Fleet monitor mudah dipakai tanpa bantuan.',
  'Saya memahami status setiap pengemudi di video wall.',
  'Saya memahami kelas dan skor pada kotak (tile) pengemudi.',
  'Saya cepat melihat setiap alert baru.',
  'Tombol "Mark handled" cocok dengan cara saya menangani alert.',
  'Halaman detail menunjukkan perilaku seorang pengemudi selama trip.',
  'Panel model memberi tahu saya seberapa baik model bekerja.',
  'Menurut saya, monitor seperti ini berguna untuk armada sungguhan.',
  'Secara keseluruhan, saya puas dengan fleet monitor ini.',
];

const SHORT_ANSWERS = [
  'Apa yang sudah baik dari fleet monitor?',
  'Apa yang salah atau kurang jelas dari fleet monitor?',
  'Untuk memutuskan sebuah alert, apakah Anda perlu melihat gambar kamera, atau kelasnya saja sudah cukup?',
  'Perubahan apa yang paling Anda inginkan lebih dulu?',
];
const THANKS = 'Terima kasih. Jawaban Anda sudah tersimpan.';

function createUserTestForm() {
  // The counts of docs/recording/user_test.md. A changed list must change that file too.
  if (STATEMENTS.length !== 9 || SHORT_ANSWERS.length !== 4) {
    throw new Error('The form needs the 9 statements and the 4 short answers of user_test.md.');
  }
  const form = FormApp.create(TITLE)
    .setDescription(DESCRIPTION)
    .setCollectEmail(false)  // no e-mail address, so the answers carry no name
    .setLimitOneResponsePerUser(false)  // true needs a Google sign-in of each person
    .setAllowResponseEdits(false)
    .setShowLinkToRespondAgain(false)
    .setProgressBar(true)
    .setConfirmationMessage(THANKS);

  // Part 1: the consent. The answer "Tidak setuju" ends the form.
  form.addSectionHeaderItem().setTitle('Persetujuan').setHelpText(CONSENT.map(s => '- ' + s).join('\n'));
  const consent = form.addMultipleChoiceItem().setTitle(CONSENT_QUESTION).setRequired(true);
  consent.setChoices([
    consent.createChoice('Ya, saya setuju', FormApp.PageNavigationType.CONTINUE),
    consent.createChoice('Tidak setuju', FormApp.PageNavigationType.SUBMIT),
  ]);

  // Part 2: the person, before the tasks. The person keeps the page open during the tasks.
  form.addPageBreakItem().setTitle('Tentang Anda').setHelpText('Isi bagian ini sebelum tugas dimulai.');
  form.addTextItem().setTitle('Kode peserta').setHelpText('Tester memberi kode ini, misalnya u01.').setRequired(true)
    .setValidation(FormApp.createTextValidation()
      .setHelpText('Tulis kode dalam bentuk u01.')
      .requireTextMatchesPattern('^u[0-9]{2}$')
      .build());
  form.addTextItem().setTitle('Pekerjaan atau bidang studi Anda').setHelpText('Contoh: mahasiswa.').setRequired(true);
  form.addMultipleChoiceItem().setTitle(EXPERIENCE).setChoiceValues(['Ya', 'Tidak']).setRequired(true);
  form.addSectionHeaderItem().setTitle('Berhenti di sini dulu').setHelpText(PAUSE);

  // Part 3: the statements, after the tasks.
  form.addPageBreakItem().setTitle('Pernyataan').setHelpText(SCALE_HELP);
  STATEMENTS.forEach((s, i) => {
    form.addScaleItem().setTitle(`${i + 1}. ${s}`).setBounds(1, 5).setLabels(LOW, HIGH).setRequired(true);
  });

  // Part 4: the short answers. They are optional, so that no person writes an answer only to finish the form.
  form.addPageBreakItem().setTitle('Jawaban singkat').setHelpText('Tulis jawaban dengan kata-kata Anda sendiri.');
  SHORT_ANSWERS.forEach(q => form.addParagraphTextItem().setTitle(q));

  // A form that a script makes can start unpublished. Only newer versions of FormApp have setPublished.
  if (typeof form.setPublished === 'function') {
    form.setPublished(true);
  }
  Logger.log('Link for the persons: ' + form.getPublishedUrl());
  Logger.log('Link to edit the form and to read the answers: ' + form.getEditUrl());
}
