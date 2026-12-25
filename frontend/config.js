// Where the API runs. Put the address of your cloud backend here before publishing.
const CLOUD_API = "https://your-backend.example.com";

const onThisComputer = ["localhost", "127.0.0.1", ""].includes(location.hostname);
export const API = onThisComputer ? "http://127.0.0.1:8000" : CLOUD_API;
